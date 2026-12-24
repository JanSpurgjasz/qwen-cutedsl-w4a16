import argparse
import asyncio
import json
import os
import subprocess
import sys
import textwrap
import time
import uuid

MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
MAX_NEW_TOKENS = 210

DOC_CHUNK = (
    "Architectural Notes on SM 8.9 (Ada Lovelace) W4A16 LLM Inference Optimization:\n"
    "- Memory layout W_nt2 stores INT4 weights as [K // 2, N] uint8 where each byte packs two K-strided "
    "nibbles (k and k+64) so a single 128-bit coalesced load feeds Tensor Core MMA without transposing.\n"
    "- Bit-exact register dequantization uses inline PTX lop3.b32 (0xEA) with 0x03C003C0/0x4C004C00 "
    "masks and fused fma.rn.f16x2 to unpack INT4 -> FP16 directly inside registers with zero SMEM roundtrip.\n"
    "- Fused W4A16 SwiGLU computes SiLU(X @ W_gate) * (X @ W_up) in a single pass, reading activations once "
    "and eliminating the [M, 2*intermediate] intermediate buffer (cutting peak activation VRAM by ~46%).\n"
    "- Hybrid dispatch routes M=1 to CuTe DSL Split-K GEMV, small-batch M=2..24 to low-overhead L2-resident "
    "tiles, and M>=25 MLP / M>=64 prefill to Tensor Core NT2 + Fused SwiGLU kernels compatible with CUDA Graphs.\n\n"
)

PROMPT = (
    "You are a senior CUDA performance engineer. Read the technical specification below:\n\n"
    + (DOC_CHUNK * 12)
    + "Based strictly on the notes above, write a crisp, well-structured explanation with 4 bullet points "
    "covering: (1) W_nt2 layout, (2) inline PTX lop3 dequantization, (3) Fused SwiGLU VRAM/bandwidth gains, "
    "and (4) why hybrid routing beats a single static kernel. Keep it concise and technical."
)


async def _stream_vllm_worker(mode: str, out_json: str) -> None:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine

    engine_args = AsyncEngineArgs(
        model=MODEL,
        dtype="float16",
        quantization=None if mode == "marlin" else "cutedsl_awq",
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        enforce_eager=False,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)

    sp_warm = SamplingParams(temperature=0.0, max_tokens=16)
    async for _ in engine.generate("Warmup prompt for CUDA graphs.", sp_warm, request_id="warm"):
        pass

    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    req_id = f"demo-{mode}-{uuid.uuid4().hex[:6]}"

    events, prev_text, prompt_tokens, out_tokens, ttft = [], "", 0, 0, None
    t0 = time.perf_counter()

    async for req_out in engine.generate(PROMPT, sp, request_id=req_id):
        now = time.perf_counter() - t0
        if req_out.prompt_token_ids:
            prompt_tokens = len(req_out.prompt_token_ids)
        out = req_out.outputs[0]
        cur_text = out.text
        cur_tok = len(out.token_ids)
        if cur_tok > 0 and ttft is None:
            ttft = now
        if cur_text != prev_text or cur_tok != out_tokens:
            events.append({"t": round(now, 4), "text": cur_text, "tok": cur_tok})
            prev_text = cur_text
            out_tokens = cur_tok

    total_t = time.perf_counter() - t0
    dec_t = max(total_t - (ttft or 0.0), 1e-6)
    payload = {
        "mode": mode,
        "prompt_tokens": prompt_tokens,
        "output_tokens": out_tokens,
        "ttft_s": round(ttft or total_t, 4),
        "total_s": round(total_t, 4),
        "decode_tok_s": round(max(out_tokens - 1, 1) / dec_t, 1),
        "e2e_tok_s": round(out_tokens / max(total_t, 1e-6), 1),
        "events": events,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    if hasattr(engine, "shutdown"):
        engine.shutdown()


def _stream_pytorch_worker(out_json: str) -> None:
    import torch
    from benchmark.bench_pytorch_baseline_7b import load_pure_pytorch_fp16_model

    torch.cuda.set_per_process_memory_fraction(0.97)
    model, tok = load_pure_pytorch_fp16_model()

    # Warmup SDPA + cuBLAS
    with torch.inference_mode():
        w_ids = torch.randint(300, 10000, (1, 64), device="cuda", dtype=torch.long)
        w_out = model(input_ids=w_ids, use_cache=True)
        pkv_w = w_out.past_key_values
        nt_w = w_out.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(8):
            w_out = model(input_ids=nt_w, past_key_values=pkv_w, use_cache=True)
            nt_w = w_out.logits[:, -1:, :].argmax(dim=-1)
            pkv_w = w_out.past_key_values
        del w_ids, w_out, pkv_w, nt_w
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    input_ids = tok(PROMPT, return_tensors="pt").input_ids.to("cuda")
    prompt_tokens = int(input_ids.shape[1])
    eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    if getattr(model.config, "eos_token_id", None) is not None:
        cfg_eos = model.config.eos_token_id
        eos_ids.update(cfg_eos if isinstance(cfg_eos, list) else [cfg_eos])

    gen_ids, events = [], []
    ttft = None

    def _forward_last(ids, pkv=None):
        try:
            return model(input_ids=ids, past_key_values=pkv, use_cache=True, logits_to_keep=1)
        except TypeError:
            return model(input_ids=ids, past_key_values=pkv, use_cache=True)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = _forward_last(input_ids, None)
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        pkv = out.past_key_values
        tok_id = int(next_tok.item())
        torch.cuda.synchronize()
        ttft = time.perf_counter() - t0
        gen_ids.append(tok_id)
        events.append({"t": round(ttft, 4), "text": tok.decode(gen_ids, skip_special_tokens=True), "tok": 1})

        for step in range(1, MAX_NEW_TOKENS):
            if tok_id in eos_ids:
                break
            out = _forward_last(next_tok, pkv)
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            pkv = out.past_key_values
            tok_id = int(next_tok.item())
            torch.cuda.synchronize()
            now = time.perf_counter() - t0
            gen_ids.append(tok_id)
            events.append({
                "t": round(now, 4),
                "text": tok.decode(gen_ids, skip_special_tokens=True),
                "tok": len(gen_ids),
            })

    total_t = time.perf_counter() - t0
    out_tokens = len(gen_ids)
    dec_t = max(total_t - ttft, 1e-6)
    payload = {
        "mode": "pytorch_fp16",
        "prompt_tokens": prompt_tokens,
        "output_tokens": out_tokens,
        "ttft_s": round(ttft, 4),
        "total_s": round(total_t, 4),
        "decode_tok_s": round(max(out_tokens - 1, 1) / dec_t, 1),
        "e2e_tok_s": round(out_tokens / max(total_t, 1e-6), 1),
        "events": events,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)


def render_gif_3way(pt_data: dict, marlin_data: dict, cute_data: dict, out_gif: str) -> None:
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    reg_path = font_manager.findfont("DejaVu Sans Mono")
    bold_path = font_manager.findfont("DejaVu Sans Mono:weight=bold")

    f_title = ImageFont.truetype(bold_path, 16)
    f_head = ImageFont.truetype(bold_path, 13)
    f_meta = ImageFont.truetype(reg_path, 11)
    f_body = ImageFont.truetype(reg_path, 11)
    f_badge = ImageFont.truetype(bold_path, 12)

    W, H = 1440, 640
    BG = (13, 17, 23)
    PANEL = (22, 27, 34)
    BORDER = (48, 54, 61)
    ORANGE = (210, 153, 34)
    RED = (248, 81, 73)
    GREEN = (63, 185, 80)
    CYAN = (88, 166, 255)
    MUTED = (139, 148, 158)
    TEXT = (230, 237, 243)

    fps = 16
    dt = 1.0 / fps
    max_t = max(pt_data["total_s"], marlin_data["total_s"], cute_data["total_s"])
    n_frames = int(max_t * fps) + 1

    def state_at(data, t):
        cur_text, cur_tok = "", 0
        for ev in data["events"]:
            if ev["t"] <= t:
                cur_text, cur_tok = ev["text"], ev["tok"]
            else:
                break
        done = t >= data["total_s"]
        elapsed = min(t, data["total_s"])
        ttft = data["ttft_s"]
        if cur_tok == 0:
            status = f"PREFILLING {data['prompt_tokens']} tok..."
            live_dec = 0.0
        else:
            dec_elapsed = max(elapsed - ttft, 1e-4)
            live_dec = (cur_tok - 1) / dec_elapsed if cur_tok > 1 else 0.0
            if done:
                status = f"DONE in {data['total_s']:.2f}s"
                live_dec = data["decode_tok_s"]
            else:
                status = "STREAMING"
        return cur_text, cur_tok, elapsed, status, live_dec, done

    def wrap_lines(text, width=60, max_lines=25):
        lines = []
        for para in text.split("\n"):
            if not para.strip():
                lines.append("")
            else:
                lines.extend(textwrap.wrap(para, width=width, break_long_words=True, break_on_hyphens=False))
        return lines[-max_lines:]

    panels_spec = [
        (14, 58, 476, 626, "Pure PyTorch FP16 (transformers)", pt_data, ORANGE, "Weights: 14.2 GiB | OOM @ B=4"),
        (489, 58, 951, 626, "AWQ-Marlin (vLLM default)", marlin_data, RED, "Weights: 5.3 GiB | Act: 1.04 GiB"),
        (964, 58, 1426, 626, "CuTeDSL-AWQ (NT2 + SwiGLU)", cute_data, GREEN, "Weights: 5.4 GiB | Act: 0.57 GiB"),
    ]

    frames, durations = [], []
    for fi in range(n_frames + 1):
        t = min(fi * dt, max_t)
        img = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(img)

        dr.rectangle([0, 0, W, 44], fill=PANEL)
        dr.line([0, 44, W, 44], fill=BORDER, width=1)
        for idx, col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            dr.ellipse([16 + idx * 20, 16, 28 + idx * 20, 28], fill=col)

        title = (
            f"Qwen2.5-7B-Instruct (RTX 4070 Ti Super 16 GB)  |  Real-Time 1:1 Streaming  |  "
            f"Prompt: {cute_data['prompt_tokens']} tok → {MAX_NEW_TOKENS} tok"
        )
        dr.text((88, 13), title, font=f_title, fill=TEXT)
        dr.text((W - 118, 14), f"t = {t:4.2f}s", font=f_head, fill=CYAN)

        for x0, y0, x1, y1, label, data, accent, mem_note in panels_spec:
            cur_text, cur_tok, elapsed, status, live_dec, done = state_at(data, t)
            dr.rounded_rectangle(
                [x0, y0, x1, y1], radius=10, fill=PANEL,
                outline=accent if done else BORDER, width=2 if done else 1,
            )

            dr.text((x0 + 14, y0 + 11), label, font=f_head, fill=accent)
            dr.text((x0 + 14, y0 + 30), mem_note, font=f_meta, fill=MUTED)

            ttft_str = f"{data['ttft_s']*1000:4.0f}ms" if cur_tok > 0 else f"{elapsed*1000:4.0f}ms"
            e2e_rate = cur_tok / max(elapsed, 1e-4) if cur_tok > 0 else 0.0
            meta_line = f"TTFT:{ttft_str} | Dec:{live_dec:5.1f}/s | E2E:{e2e_rate:4.1f}/s | {cur_tok:>3}/{data['output_tokens']}"
            dr.text((x0 + 14, y0 + 48), meta_line, font=f_meta, fill=TEXT)

            bx0, by0, bx1, by1 = x0 + 14, y0 + 68, x1 - 14, y0 + 77
            dr.rounded_rectangle([bx0, by0, bx1, by1], radius=4, fill=(33, 38, 45))
            frac = cur_tok / max(data["output_tokens"], 1)
            if frac > 0:
                dr.rounded_rectangle([bx0, by0, int(bx0 + (bx1 - bx0) * frac), by1], radius=4, fill=accent)

            st_col = accent if done else (ORANGE if cur_tok == 0 else CYAN)
            dr.text((x0 + 14, y0 + 83), f"[{status}]", font=f_badge, fill=st_col)
            if done and label.startswith("CuTeDSL"):
                sp_pt = pt_data["total_s"] / max(cute_data["total_s"], 1e-6)
                sp_ml_ttft = marlin_data["ttft_s"] / max(cute_data["ttft_s"], 1e-6)
                dr.text((x0 + 165, y0 + 83), f"{sp_pt:.2f}x vs PyTorch | TTFT {sp_ml_ttft:.2f}x vs ML", font=f_badge, fill=GREEN)

            dr.line([x0 + 10, y0 + 105, x1 - 10, y0 + 105], fill=BORDER, width=1)

            lines = wrap_lines(cur_text, width=60, max_lines=25)
            yy = y0 + 114
            for li, line in enumerate(lines):
                cursor = " ▋" if (not done and cur_tok > 0 and li == len(lines) - 1) else ""
                dr.text((x0 + 14, yy), line + cursor, font=f_body, fill=TEXT)
                yy += 18

            if cur_tok == 0:
                dots = "." * ((fi // 3) % 4)
                dr.text((x0 + 14, y0 + 122), f"Prefilling {data['prompt_tokens']} prompt tokens{dots}", font=f_body, fill=ORANGE)

        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=96))
        durations.append(int(dt * 1000))

    # 3-sekundowa pauza na ostatniej klatce (bez duplikowania klatek -> mały plik GIF!)
    durations[-1] = 3000
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_mb = os.path.getsize(out_gif) / (1024 * 1024)
    print(f"Zapisano 3-panelowy GIF: {out_gif} ({size_mb:.2f} MB, {len(frames)} klatek, 1:1 real-time)")
    for lbl, d in (("Pure PyTorch FP16", pt_data), ("AWQ-Marlin", marlin_data), ("CuTeDSL-AWQ", cute_data)):
        print(f"  {lbl:<18}: TTFT={d['ttft_s']*1000:4.0f}ms | Total={d['total_s']:4.2f}s | Decode={d['decode_tok_s']:5.1f} tok/s | E2E={d['e2e_tok_s']:4.1f} tok/s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["pytorch", "marlin", "cutedsl"], default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--reuse-vllm", action="store_true", help="Użyj zapisanych śladów marlin/cutedsl jeśli istnieją")
    args = parser.parse_args()

    if args.worker == "pytorch":
        _stream_pytorch_worker(args.out)
        return
    if args.worker in ("marlin", "cutedsl"):
        asyncio.run(_stream_vllm_worker(args.worker, args.out))
        return

    os.makedirs("assets", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    data = {}
    for mode in ("pytorch", "marlin", "cutedsl"):
        out_j = f"results/demo_stream_{mode}.json"
        if args.reuse_vllm and mode in ("marlin", "cutedsl") and os.path.exists(out_j):
            print(f">>> Używam istniejącego śladu {out_j}")
            data[mode] = json.load(open(out_j))
            continue
        env = os.environ.copy()
        if mode == "cutedsl":
            env["CUTEDSL_FUSE_SWIGLU"] = "1"
        print(f"\n>>> Nagrywam real-time streaming 7B: {mode} ...", flush=True)
        subprocess.run([sys.executable, __file__, "--worker", mode, "--out", out_j], env=env, check=True)
        data[mode] = json.load(open(out_j))

    render_gif_3way(data["pytorch"], data["marlin"], data["cutedsl"], "assets/demo_streaming.gif")


if __name__ == "__main__":
    main()
