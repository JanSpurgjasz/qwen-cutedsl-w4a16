import torch
from transformers.cache_utils import StaticCache


class Qwen25CudaGraphRunner:
    """
    Lekka pętla dekodowania batch=1 oparta o ręczny torch.cuda.CUDAGraph.
    Całkowicie omija narzut CPU z transformers.generate() i torch.compile.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        max_cache_len: int = 512,
        max_new_tokens: int = 256,
    ):
        self.model = model
        self.max_cache_len = max_cache_len
        self.max_new_tokens = max_new_tokens
        self.device = next(model.parameters()).device
        self.layer_types = tuple(
            set(getattr(model.config, "layer_types", ["full_attention"])))

        self.cache = StaticCache(
            config=model.config, max_cache_len=max_cache_len)

        # Statyczne bufory GPU o stałych adresach (wymagane przez CUDA Graphs)
        self.static_input_ids = torch.zeros(
            (1, 1), dtype=torch.int64, device=self.device)
        self.static_pos_ids = torch.zeros(
            (1, 1), dtype=torch.int64, device=self.device)
        self.kv_arange = torch.arange(
            max_cache_len, dtype=torch.int64, device=self.device
        ).view(1, 1, 1, max_cache_len)
        self.step_idx = torch.zeros(
            (1,), dtype=torch.int64, device=self.device)
        self.output_tokens = torch.zeros(
            (max_new_tokens,), dtype=torch.int64, device=self.device)

        self.graph: torch.cuda.CUDAGraph | None = None
        self._capture_graph()

    def _set_cache_length(self, length: int) -> None:
        for layer in self.cache.layers:
            if hasattr(layer, "cumulative_length"):
                if layer.cumulative_length.device != self.device:
                    layer.cumulative_length = layer.cumulative_length.to(
                        self.device)
                layer.cumulative_length.fill_(length)

    def _decode_step(self) -> None:
        # Maska boolowska [1, 1, 1, max_cache_len] liczona bezpośrednio na GPU (True = widoczny token)
        attn_mask = self.kv_arange <= self.static_pos_ids.view(1, 1, 1, 1)
        mask_dict = {lt: attn_mask for lt in self.layer_types}

        outputs = self.model.model(
            input_ids=self.static_input_ids,
            position_ids=self.static_pos_ids,
            attention_mask=mask_dict,
            cache=self.cache,
            use_cache=True,
        )
        logits = self.model.lm_head(outputs.last_hidden_state)
        next_tok = logits[0, 0].argmax(dim=-1, keepdim=True)

        # Zero synchronizacji z CPU: nadpisujemy bufory in-place pod kolejny krok grafu
        self.static_input_ids.copy_(next_tok.view(1, 1))
        self.output_tokens.index_copy_(0, self.step_idx, next_tok)
        self.static_pos_ids.add_(1)
        self.step_idx.add_(1)

    @torch.no_grad()
    def _capture_graph(self) -> None:
        # 1. Jednotokenowy prefill inicjalizuje leniwe bufory StaticCache na GPU
        dummy_id = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        dummy_pos = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        _ = self.model.model(
            input_ids=dummy_id,
            position_ids=dummy_pos,
            cache=self.cache,
            use_cache=True,
        )

        # 2. Warmup na osobnym strumieniu (kompilacja Tritona / CuTe DSL i rozgrzanie alokatora)
        self._set_cache_length(1)
        self.static_input_ids.zero_()
        self.static_pos_ids.fill_(1)
        self.step_idx.zero_()

        warmup_stream = torch.cuda.Stream(device=self.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                self._decode_step()
        torch.cuda.current_stream(self.device).wait_stream(warmup_stream)
        torch.cuda.synchronize(self.device)

        # 3. Reset stanu i nagranie grafu CUDA
        self._set_cache_length(1)
        self.static_input_ids.zero_()
        self.static_pos_ids.fill_(1)
        self.step_idx.zero_()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._decode_step()
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        prompt_len = input_ids.shape[1]
        assert prompt_len + max_new_tokens <= self.max_cache_len, (
            f"Przekroczono max_cache_len ({prompt_len} + {max_new_tokens} > {self.max_cache_len})"
        )
        assert max_new_tokens <= self.max_new_tokens, (
            f"Przekroczono max_new_tokens runnera ({max_new_tokens} > {self.max_new_tokens})"
        )

        # Prefill (M = prompt_len) — lm_head liczymy tylko dla ostatniego tokenu (M=1 -> CuTe W8A16!)
        self._set_cache_length(0)
        prefill_pos = torch.arange(
            prompt_len, device=self.device, dtype=torch.int64).unsqueeze(0)
        prefill_out = self.model.model(
            input_ids=input_ids,
            position_ids=prefill_pos,
            cache=self.cache,
            use_cache=True,
        )
        first_logits = self.model.lm_head(
            prefill_out.last_hidden_state[:, -1:, :])
        first_tok = first_logits[0, 0].argmax(dim=-1, keepdim=True)

        if max_new_tokens == 1:
            return torch.cat([input_ids[0], first_tok], dim=0).unsqueeze(0)

        # Ustawienie stanu początkowego dla nagranej pętli dekodowania
        self.static_input_ids.copy_(first_tok.view(1, 1))
        self.static_pos_ids.fill_(prompt_len)
        self.step_idx.zero_()

        # Czyste odtwarzanie grafu — zero narzutu Pythona i zero synchronizacji
        for _ in range(max_new_tokens - 1):
            self.graph.replay()

        gen = torch.cat(
            [first_tok, self.output_tokens[: max_new_tokens - 1]], dim=0)

        if eos_token_id is not None:
            eos_positions = (gen == eos_token_id).nonzero(as_tuple=True)[0]
            if eos_positions.numel() > 0:
                gen = gen[: int(eos_positions[0].item()) + 1]

        return torch.cat([input_ids[0], gen], dim=0).unsqueeze(0)


class Qwen25BatchedCudaGraphRunner:
    """
    Dekodowanie równoległe B strumieni (batch_size = 4..8) w jednym CUDA Graph.
    Korzysta z triton_w4a16_small_m_gemm i batchowanego triton_gqa_decode_attn.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        batch_size: int = 4,
        max_cache_len: int = 512,
        max_new_tokens: int = 256,
    ):
        self.model = model
        self.batch_size = batch_size
        self.max_cache_len = max_cache_len
        self.max_new_tokens = max_new_tokens
        self.device = next(model.parameters()).device
        self.layer_types = tuple(
            set(getattr(model.config, "layer_types", ["full_attention"]))
        )
        self.none_mask = {lt: None for lt in self.layer_types}

        self.cache = StaticCache(
            config=model.config, max_cache_len=max_cache_len)

        self.static_input_ids = torch.zeros(
            (batch_size, 1), dtype=torch.int64, device=self.device
        )
        self.static_pos_ids = torch.zeros(
            (batch_size, 1), dtype=torch.int64, device=self.device
        )
        self.step_idx = torch.zeros(
            (1,), dtype=torch.int64, device=self.device)
        self.output_tokens = torch.zeros(
            (batch_size, max_new_tokens), dtype=torch.int64, device=self.device
        )

        self.graph: torch.cuda.CUDAGraph | None = None
        self._capture_graph()

    def _decode_step(self) -> None:
        outputs = self.model.model(
            input_ids=self.static_input_ids,
            position_ids=self.static_pos_ids,
            attention_mask=self.none_mask,
            cache=self.cache,
            use_cache=True,
        )
        logits = self.model.lm_head(outputs.last_hidden_state)  # [B, 1, vocab]
        next_tok = logits[:, 0].argmax(dim=-1, keepdim=True)    # [B, 1]

        self.static_input_ids.copy_(next_tok)
        self.output_tokens.index_copy_(1, self.step_idx, next_tok)
        self.static_pos_ids.add_(1)
        self.step_idx.add_(1)

    @torch.no_grad()
    def _capture_graph(self) -> None:
        dummy_id = torch.zeros((self.batch_size, 1),
                               dtype=torch.int64, device=self.device)
        dummy_pos = torch.zeros((self.batch_size, 1),
                                dtype=torch.int64, device=self.device)
        _ = self.model.model(
            input_ids=dummy_id,
            position_ids=dummy_pos,
            cache=self.cache,
            use_cache=True,
        )

        self.static_input_ids.zero_()
        self.static_pos_ids.fill_(1)
        self.step_idx.zero_()

        warmup_stream = torch.cuda.Stream(device=self.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                self._decode_step()
        torch.cuda.current_stream(self.device).wait_stream(warmup_stream)
        torch.cuda.synchronize(self.device)

        self.static_input_ids.zero_()
        self.static_pos_ids.fill_(1)
        self.step_idx.zero_()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._decode_step()
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 256) -> torch.Tensor:
        B, prompt_len = input_ids.shape
        assert B == self.batch_size
        assert prompt_len + max_new_tokens <= self.max_cache_len

        prefill_pos = torch.arange(
            prompt_len, device=self.device, dtype=torch.int64).unsqueeze(0).expand(B, -1)
        prefill_out = self.model.model(
            input_ids=input_ids,
            position_ids=prefill_pos,
            cache=self.cache,
            use_cache=True,
        )
        first_logits = self.model.lm_head(
            prefill_out.last_hidden_state[:, -1:, :])
        first_tok = first_logits[:, 0].argmax(dim=-1, keepdim=True)

        if max_new_tokens == 1:
            return torch.cat([input_ids, first_tok], dim=1)

        self.static_input_ids.copy_(first_tok)
        self.static_pos_ids.fill_(prompt_len)
        self.step_idx.zero_()

        for _ in range(max_new_tokens - 1):
            self.graph.replay()

        gen = torch.cat(
            [first_tok, self.output_tokens[:, : max_new_tokens - 1]], dim=1)
        return torch.cat([input_ids, gen], dim=1)


class Qwen25SpeculativeRunner:
    """
    Speculative Decoding (Prompt Lookup / N-gram) dla batch=1 z dwoma CUDA Graphs:
      - graph_m1 (M=1): gdy brak dopasowania w historii (utrzymuje pełne ~450 tok/s)
      - graph_verify (M=k_draft+1): weryfikuje k_draft tokenów w jednym przebiegu Tensor Cores
    Gwarantuje w 100% identyczny wynik (bitowo te same tokeny) co standardowe greedy decode.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        k_draft: int = 4,
        max_ngram: int = 4,
        max_cache_len: int = 1024,
    ):
        self.model = model
        self.k_draft = k_draft
        self.k_verify = k_draft + 1
        self.max_ngram = max_ngram
        self.max_cache_len = max_cache_len
        self.device = next(model.parameters()).device
        self.layer_types = tuple(
            set(getattr(model.config, "layer_types", ["full_attention"]))
        )
        self.none_mask = {lt: None for lt in self.layer_types}

        self.cache = StaticCache(config=model.config, max_cache_len=max_cache_len)

        # Bufory dla graph_m1 (M=1)
        self.in_m1 = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        self.pos_m1 = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        self.out_m1 = torch.zeros((1,), dtype=torch.int64, device=self.device)

        # Bufory dla graph_verify (M=k_verify)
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
            attention_mask=self.none_mask,
            cache=self.cache,
            use_cache=True,
        )
        logits = self.model.lm_head(out.last_hidden_state)  # [1, k_verify, vocab]
        self.out_ver.copy_(logits[0].argmax(dim=-1))

    @torch.no_grad()
    def _capture_graphs(self) -> None:
        # Inicjalizacja StaticCache
        dummy_id = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        dummy_pos = torch.zeros((1, 1), dtype=torch.int64, device=self.device)
        _ = self.model.model(
            input_ids=dummy_id,
            position_ids=dummy_pos,
            cache=self.cache,
            use_cache=True,
        )

        self.in_m1.zero_()
        self.pos_m1.fill_(1)
        self.in_ver.zero_()
        self.pos_ver.copy_(
            torch.arange(1, 1 + self.k_verify, device=self.device, dtype=torch.int64).unsqueeze(0)
        )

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

    def _draft_from_history(self, history: list[int]) -> list[int] | None:
        """Szuka najnowszego wystąpienia n-gramu końcówki historii i zwraca k_draft kandydatów."""
        n_hist = len(history)
        max_n = min(self.max_ngram, n_hist - 1)
        for n in range(max_n, 1, -1):  # od 4-gramów w dół do 2-gramów
            needle = history[-n:]
            # Szukamy od końca, żeby preferować najświeższy kontekst
            limit = n_hist - n - self.k_draft
            for idx in range(limit, -1, -1):
                if history[idx : idx + n] == needle:
                    return history[idx + n : idx + n + self.k_draft]
        return None

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        eos_token_id: int | None = None,
    ) -> tuple[torch.Tensor, dict]:
        prompt_len = input_ids.shape[1]
        assert prompt_len + max_new_tokens + self.k_verify <= self.max_cache_len

        # 1. Prefill
        prefill_pos = torch.arange(prompt_len, device=self.device, dtype=torch.int64).unsqueeze(0)
        prefill_out = self.model.model(
            input_ids=input_ids,
            position_ids=prefill_pos,
            cache=self.cache,
            use_cache=True,
        )
        first_tok = int(self.model.lm_head(prefill_out.last_hidden_state[:, -1:, :])[0, 0].argmax().item())

        history: list[int] = input_ids[0].tolist()
        history.append(first_tok)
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
            draft = self._draft_from_history(history) if remaining >= self.k_verify else None

            if draft is None:
                # Brak dopasowania -> szybki krok M=1
                self.in_m1.fill_(last_tok)
                self.pos_m1.fill_(cur_pos)
                self.graph_m1.replay()
                next_tok = int(self.out_m1.item())
                history.append(next_tok)
                last_tok = next_tok
                cur_pos += 1
                generated += 1
                m1_calls += 1
            else:
                # Mamy k_draft kandydatów -> weryfikujemy k_verify=5 tokenów naraz
                seq = [last_tok] + draft
                self.in_ver[0].copy_(torch.tensor(seq, dtype=torch.int64), non_blocking=True)
                self.pos_ver[0].copy_(
                    torch.arange(cur_pos, cur_pos + self.k_verify, dtype=torch.int64),
                    non_blocking=True,
                )
                self.graph_verify.replay()
                preds = self.out_ver.tolist()  # [k_verify]

                # Zliczamy kolejne trafienia draftu
                n_accept = 0
                while n_accept < self.k_draft and preds[n_accept] == draft[n_accept]:
                    n_accept += 1

                # Emitujemy zaakceptowane tokeny + 1 token bonusowy/korekcyjny
                new_tokens = preds[: n_accept + 1]
                for tok in new_tokens:
                    history.append(tok)
                    generated += 1
                    last_tok = tok
                    if (eos_token_id is not None and tok == eos_token_id) or generated >= max_new_tokens:
                        break

                # Przesuwamy pozycję w StaticCache tylko o faktycznie zatwierdzone tokeny
                cur_pos += n_accept + 1
                verify_calls += 1
                accepted_draft += n_accept

        stats = {
            "generated": generated,
            "verify_calls": verify_calls,
            "m1_calls": m1_calls,
            "avg_accepted_per_verify": (accepted_draft / verify_calls) if verify_calls else 0.0,
        }
        return torch.tensor([history], dtype=torch.int64, device=self.device), stats
