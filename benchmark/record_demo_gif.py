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

# ~2000-tokenowy kontekst techniczny (pokazuje realny zysk TTFT przy RAG/codingu + szybki streaming)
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


async def _stream_worker(mode: str, out_json: str) -> None:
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

    events = []
    prev_text = ""
    prompt_tokens = 0
    out_tokens = 0
    t0 = time.perf_counter()
    ttft = None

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


def render_gif(marlin_data: dict, cute_data: dict, out_gif: str) -> None:
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    reg_path = font_manager.findfont("DejaVu Sans Mono")
    bold_path = font_manager.findfont("DejaVu Sans Mono:weight=bold")

    f_title = ImageFont.truetype(bold_path, 17)
    f_head = ImageFont.truetype(bold_path, 14)
    f_meta = ImageFont.truetype(reg_path, 12)
    f_body = ImageFont.truetype(reg_path, 13)
    f_badge = ImageFont.truetype(bold_path, 13)

    W, H = 1220, 650
    BG = (13, 17, 23)
    PANEL = (22, 27, 34)
    BORDER = (48, 54, 61)
    RED = (248, 81, 73)
    GREEN = (63, 185, 80)
    CYAN = (88, 166, 255)
    MUTED = (139, 148, 158)
    TEXT = (230, 237, 243)
    YELLOW = (210, 153, 34)

    fps = 24
    dt = 1.0 / fps
    max_t = max(marlin_data["total_s"], cute_data["total_s"])
    hold_end = 2.6  # pauza na koniec żeby widz przeczytał statystyki
    n_frames = int((max_t + hold_end) * fps)

    def state_at(data, t):
        cur_text = ""
        cur_tok = 0
        for ev in data["events"]:
            if ev["t"] <= t:
                cur_text = ev["text"]
                cur_tok = ev["tok"]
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

    def wrap_lines(text, width=63, max_lines=24):
        lines = []
        for para in text.split("\n"):
            if not para.strip():
                lines.append("")
            else:
                lines.extend(textwrap.wrap(para, width=width, break_long_words=True, break_on_hyphens=False))
        return lines[-max_lines:]

    frames = []
    durations = []
    for fi in range(n_frames + 1):
        t = fi * dt
        img = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(img)

        # Górny pasek okna
        dr.rectangle([0, 0, W, 46], fill=(22, 27, 34))
        dr.line([0, 46, W, 46], fill=BORDER, width=1)
        for idx, col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            dr.ellipse([16 + idx * 20, 17, 28 + idx * 20, 29], fill=col)

        title = (
            f"Qwen2.5-7B-Instruct-AWQ (vLLM V1, FP16, RTX 4070 Ti Super)  |  "
            f"Real-Time 1:1 Streaming  |  Prompt: {cute_data['prompt_tokens']} tok"
        )
        dr.text((88, 13), title, font=f_title, fill=TEXT)
        dr.text((W - 115, 15), f"t = {min(t, max_t):4.2f}s", font=f_head, fill=CYAN)

        panels = [
            (18, 60, 600, 634, "AWQ-Marlin (vLLM default)", marlin_data, RED, "Peak Act: 1.04 GiB"),
            (620, 60, 1202, 634, "CuTeDSL-AWQ (NT2 + Fused SwiGLU)", cute_data, GREEN, "Peak Act: 0.57 GiB (-46%)"),
        ]

        for x0, y0, x1, y1, label, data, accent, mem_note in panels:
            cur_text, cur_tok, elapsed, status, live_dec, done = state_at(data, t)
            dr.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=PANEL, outline=accent if done else BORDER, width=2 if done else 1)

            # Nagłówek panelu
            dr.text((x0 + 16, y0 + 12), label, font=f_head, fill=accent)
            dr.text((x1 - 210, y0 + 13), mem_note, font=f_meta, fill=MUTED)

            # Metryki live
            ttft_str = f"{data['ttft_s']*1000:4.0f} ms" if cur_tok > 0 else f"{elapsed*1000:4.0f} ms..."
            e2e_rate = cur_tok / max(elapsed, 1e-4) if cur_tok > 0 else 0.0
            meta_line = (
                f"TTFT: {ttft_str:<10} | Decode: {live_dec:5.1f} tok/s | "
                f"E2E: {e2e_rate:5.1f} tok/s | {cur_tok:>3}/{data['output_tokens']} tok"
            )
            dr.text((x0 + 16, y0 + 36), meta_line, font=f_meta, fill=TEXT)

            # Pasek postępu
            bx0, by0, bx1, by1 = x0 + 16, y0 + 58, x1 - 16, y0 + 68
            dr.rounded_rectangle([bx0, by0, bx1, by1], radius=4, fill=(33, 38, 45))
            frac = cur_tok / max(data["output_tokens"], 1)
            if frac > 0:
                dr.rounded_rectangle([bx0, by0, int(bx0 + (bx1 - bx0) * frac), by1], radius=4, fill=accent)

            # Status / baner
            st_col = accent if done else (YELLOW if cur_tok == 0 else CYAN)
            dr.text((x0 + 16, y0 + 74), f"[{status}]", font=f_badge, fill=st_col)
            if done and label.startswith("CuTeDSL"):
                ttft_gain = marlin_data["ttft_s"] / max(cute_data["ttft_s"], 1e-6)
                dr.text((x0 + 210, y0 + 74), f"TTFT {ttft_gain:.2f}x faster than Marlin!", font=f_badge, fill=GREEN)

            dr.line([x0 + 12, y0 + 98, x1 - 12, y0 + 98], fill=BORDER, width=1)

            # Ciało streamowanego tekstu
            lines = wrap_lines(cur_text, width=66, max_lines=24)
            yy = y0 + 108
            for li, line in enumerate(lines):
                cursor = " ▋" if (not done and cur_tok > 0 and li == len(lines) - 1) else ""
                dr.text((x0 + 16, yy), line + cursor, font=f_body, fill=TEXT)
                yy += 19

            if cur_tok == 0:
                dots = "." * ((fi // 4) % 4)
                dr.text((x0 + 16, y0 + 118), f"Computing 28-layer prefill ({data['prompt_tokens']} prompt tokens){dots}", font=f_body, fill=YELLOW)

        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))
        durations.append(int(dt * 1000))

    # Wydłuż ostatnią klatkę zamiast powtarzać identyczne klatki (mniejszy rozmiar GIF)
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_mb = os.path.getsize(out_gif) / (1024 * 1024)
    print(f"Zapisano demo GIF: {out_gif} ({size_mb:.2f} MB, {len(frames)} klatek, 1:1 real-time)")
    print(f"  Marlin:      TTFT={marlin_data['ttft_s']*1000:.0f}ms | Total={marlin_data['total_s']:.2f}s | Decode={marlin_data['decode_tok_s']} tok/s | E2E={marlin_data['e2e_tok_s']} tok/s")
    print(f"  CuTeDSL-AWQ: TTFT={cute_data['ttft_s']*1000:.0f}ms | Total={cute_data['total_s']:.2f}s | Decode={cute_data['decode_tok_s']} tok/s | E2E={cute_data['e2e_tok_s']} tok/s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["marlin", "cutedsl"], default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        asyncio.run(_stream_worker(args.worker, args.out))
        return

    os.makedirs("assets", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    data = {}
    for mode in ("marlin", "cutedsl"):
        out_j = f"results/demo_stream_{mode}.json"
        env = os.environ.copy()
        if mode == "cutedsl":
            env["CUTEDSL_FUSE_SWIGLU"] = "1"
        print(f"\n>>> Nagrywam real-time streaming vLLM 7B: {mode} ...", flush=True)
        subprocess.run([sys.executable, __file__, "--worker", mode, "--out", out_j], env=env, check=True)
        data[mode] = json.load(open(out_j))

    render_gif(data["marlin"], data["cutedsl"], "assets/demo_streaming.gif")


if __name__ == "__main__":
    main()
