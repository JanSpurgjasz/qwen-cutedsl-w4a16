import torch
from transformers import StaticCache


class _SuffixMatcher:
    """Szybki indeks sufiksów: najdłuższe dopasowanie wsteczne + ostrożny fallback bigramowy."""

    def __init__(
        self,
        initial_tokens: list[int],
        max_match: int = 32,
        max_candidates: int = 64,
    ):
        self.tokens: list[int] = []
        self.occ: dict[int, list[int]] = {}
        self.max_match = max_match
        self.max_candidates = max_candidates
        for t in initial_tokens:
            self.append(t)

    def append(self, tok: int) -> None:
        idx = len(self.tokens)
        self.tokens.append(tok)
        lst = self.occ.get(tok)
        if lst is None:
            self.occ[tok] = [idx]
        else:
            lst.append(idx)

    def draft(self, k_draft: int, min_match: int = 2) -> list[int] | None:
        tokens = self.tokens
        n = len(tokens)
        if n < 2:
            return None
        last_tok = tokens[-1]
        occ = self.occ.get(last_tok)
        if not occ or len(occ) < 2:
            return None

        cur = n - 1
        best_len = 0
        best_pos = -1

        start_i = len(occ) - 2
        stop_i = max(-1, start_i - self.max_candidates)
        for i in range(start_i, stop_i, -1):
            p = occ[i]
            if p + 1 >= n:
                continue
            mlen = 1
            max_d = min(self.max_match, p + 1, cur)
            while mlen < max_d and tokens[p - mlen] == tokens[cur - mlen]:
                mlen += 1
            if mlen > best_len:
                best_len = mlen
                best_pos = p
                if best_len == self.max_match:
                    break

        if best_len < min_match:
            # Fallback 1-gramowy tylko gdy ten sam następnik po last_tok pojawił się min. 2 razy
            if best_len == 1 and min_match <= 2 and best_pos >= 0:
                cand_next = tokens[best_pos + 1]
                same_next = 0
                for i in range(start_i, stop_i, -1):
                    p = occ[i]
                    if p + 1 < n and tokens[p + 1] == cand_next:
                        same_next += 1
                        if same_next >= 2:
                            break
                if same_next < 2:
                    return None
            else:
                return None

        out: list[int] = []
        base = best_pos + 1
        for offset in range(k_draft):
            src = base + offset
            if src < n:
                out.append(tokens[src])
            else:
                out.append(out[src - n])
        return out


class Qwen25SuffixSpecRunner:
    """
    Bez-narzutowy runner Speculative Decoding (Suffix Matcher + 2 CUDA Graphs) dla batch=1.
    Zwraca tokeny bitowo identyczne ze standardowym greedy decode.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        k_draft: int = 4,
        max_cache_len: int = 1024,
        min_match: int = 2,
    ):
        self.model = model
        self.k_draft = k_draft
        self.k_verify = k_draft + 1
        self.max_cache_len = max_cache_len
        self.min_match = min_match
        self.device = next(model.parameters()).device
        self.layer_types = tuple(
            set(getattr(model.config, "layer_types", ["full_attention"]))
        )
        self.none_mask = {lt: None for lt in self.layer_types}

        self.cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        self.arange_gpu = torch.arange(
            max_cache_len + self.k_verify, device=self.device, dtype=torch.int64
        )

        # Statyczne bufory grafu M=1
        self.in_m1 = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        self.pos_m1 = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        self.out_m1 = torch.zeros((1,), dtype=torch.int64, device=self.device)

        # Statyczne bufory grafu M=k_verify
        self.in_ver = torch.zeros((1, self.k_verify), dtype=torch.int64, device=self.device)
        self.pos_ver = torch.zeros((1, self.k_verify), dtype=torch.int64, device=self.device)
        self.out_ver = torch.zeros((self.k_verify,), dtype=torch.int64, device=self.device)

        self.graph_m1: torch.cuda.CUDAGraph | None = None
        self.graph_verify: torch.cuda.CUDAGraph | None = None
        self._capture_graphs()

    def _step_m1(self) -> None:
        out = self.model.model(
            input_ids=self.in_m1,
            position_ids=self.pos_m1,
            cache_position=self.pos_m1.view(-1),
            attention_mask=self.none_mask,
            cache=self.cache,
            use_cache=True,
        )
        logits = self.model.lm_head(out.last_hidden_state)
        self.out_m1.copy_(logits[0, 0].argmax(dim=-1, keepdim=True))

    def _step_verify(self) -> None:
        out = self.model.model(
            input_ids=self.in_ver,
            position_ids=self.pos_ver,
            cache_position=self.pos_ver.view(-1),
            attention_mask=self.none_mask,
            cache=self.cache,
            use_cache=True,
        )
        logits = self.model.lm_head(out.last_hidden_state)
        self.out_ver.copy_(logits[0].argmax(dim=-1))

    @torch.no_grad()
    def _capture_graphs(self) -> None:
        dummy_id = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        dummy_pos = self.arange_gpu[:1].unsqueeze(0)
        _ = self.model.model(
            input_ids=dummy_id,
            position_ids=dummy_pos,
            cache_position=self.arange_gpu[:1],
            cache=self.cache,
            use_cache=True,
        )

        self.in_m1.zero_()
        self.pos_m1.copy_(self.arange_gpu[1:2].view(1, 1))
        self.in_ver.zero_()
        self.pos_ver[0].copy_(self.arange_gpu[1 : 1 + self.k_verify])

        warmup_stream = torch.cuda.Stream(device=self.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                self._step_m1()
                self._step_verify()
        torch.cuda.current_stream(self.device).wait_stream(warmup_stream)
        torch.cuda.synchronize(self.device)

        self.graph_m1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_m1):
            self._step_m1()

        self.graph_verify = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_verify):
            self._step_verify()

        torch.cuda.synchronize(self.device)

    def _reset_cache(self) -> None:
        if hasattr(self.cache, "reset"):
            self.cache.reset()
        for layer in getattr(self.cache, "layers", []):
            if hasattr(layer, "cumulative_length"):
                if isinstance(layer.cumulative_length, torch.Tensor):
                    layer.cumulative_length.zero_()
                else:
                    layer.cumulative_length = 0

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        eos_token_id: int | None = None,
    ) -> tuple[torch.Tensor, dict]:
        prompt_len = input_ids.shape[1]
        assert prompt_len + max_new_tokens + self.k_verify <= self.max_cache_len

        # 1. Reset StaticCache in-place (zachowuje adresy pod CUDA Graph) + Prefill
        self._reset_cache()
        prefill_pos = self.arange_gpu[:prompt_len]
        prefill_out = self.model.model(
            input_ids=input_ids,
            position_ids=prefill_pos.unsqueeze(0),
            cache_position=prefill_pos,
            cache=self.cache,
            use_cache=True,
        )
        first_tok = int(
            self.model.lm_head(prefill_out.last_hidden_state[:, -1:, :])[0, 0]
            .argmax()
            .item()
        )

        matcher = _SuffixMatcher(input_ids[0].tolist())
        matcher.append(first_tok)
        generated = 1
        cur_pos = prompt_len
        last_tok = first_tok

        verify_calls = 0
        accepted_draft = 0
        m1_calls = 0

        # 2. Pętla spekulatywna
        while generated < max_new_tokens:
            if eos_token_id is not None and last_tok == eos_token_id:
                break

            remaining = max_new_tokens - generated
            draft = (
                matcher.draft(self.k_draft, min_match=self.min_match)
                if remaining >= self.k_verify
                else None
            )

            if draft is None:
                self.in_m1.fill_(last_tok)
                self.pos_m1.copy_(self.arange_gpu[cur_pos : cur_pos + 1].view(1, 1))
                self.graph_m1.replay()
                next_tok = int(self.out_m1.item())
                matcher.append(next_tok)
                last_tok = next_tok
                cur_pos += 1
                generated += 1
                m1_calls += 1
            else:
                seq = [last_tok] + draft
                self.in_ver[0].copy_(torch.tensor(seq, dtype=torch.int64))
                self.pos_ver[0].copy_(self.arange_gpu[cur_pos : cur_pos + self.k_verify])
                self.graph_verify.replay()
                preds = self.out_ver.tolist()

                n_accept = 0
                while n_accept < self.k_draft and preds[n_accept] == draft[n_accept]:
                    n_accept += 1

                for tok in preds[: n_accept + 1]:
                    matcher.append(tok)
                    generated += 1
                    last_tok = tok
                    if (eos_token_id is not None and tok == eos_token_id) or generated >= max_new_tokens:
                        break

                cur_pos += n_accept + 1
                verify_calls += 1
                accepted_draft += n_accept

        total_steps = verify_calls + m1_calls
        stats = {
            "generated": generated,
            "verify_calls": verify_calls,
            "m1_calls": m1_calls,
            "avg_accepted_per_verify": round(accepted_draft / verify_calls, 2) if verify_calls else 0.0,
            "avg_tok_per_step": round(generated / max(total_steps, 1), 2),
        }
        return torch.tensor([matcher.tokens], dtype=torch.int64, device=self.device), stats
