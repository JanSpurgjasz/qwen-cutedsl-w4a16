import argparse
import json
import time
import lm_eval


PRESETS = {
    "bf16_1.5b": dict(model="Qwen/Qwen2.5-1.5B-Instruct", quantization=None, dtype="bfloat16"),
    "cutedsl_rtn_1.5b": dict(model="Qwen/Qwen2.5-1.5B-Instruct", quantization="cutedsl_w4a16", dtype="bfloat16"),
    "cutedsl_awq_bf16_1.5b": dict(model="Qwen/Qwen2.5-1.5B-Instruct-AWQ", quantization="cutedsl_awq", dtype="bfloat16"),
    "cutedsl_awq_fp16_1.5b": dict(model="Qwen/Qwen2.5-1.5B-Instruct-AWQ", quantization="cutedsl_awq", dtype="float16"),
    "marlin_awq_1.5b": dict(model="Qwen/Qwen2.5-1.5B-Instruct-AWQ", quantization=None, dtype="float16"),
    "bf16_7b": dict(model="Qwen/Qwen2.5-7B-Instruct", quantization=None, dtype="bfloat16"),
    "cutedsl_awq_fp16_7b": dict(model="Qwen/Qwen2.5-7B-Instruct-AWQ", quantization="cutedsl_awq", dtype="float16"),
    "marlin_awq_7b": dict(model="Qwen/Qwen2.5-7B-Instruct-AWQ", quantization=None, dtype="float16"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=list(PRESETS.keys()), required=True)
    parser.add_argument("--tasks", type=str, default="wikitext,gsm8k")
    parser.add_argument("--kv-dtype", choices=["auto", "fp8"], default="auto")
    parser.add_argument("--chat-template", action="store_true", help="Użyj apply_chat_template + fewshot_as_multiturn (nie dla wikitext)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=str, default="auto")
    args = parser.parse_args()

    cfg = PRESETS[args.preset]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if args.chat_template and "wikitext" in tasks:
        raise ValueError("Nie łącz --chat-template z zadaniem wikitext (uruchom je osobno).")

    model_args = {
        "pretrained": cfg["model"],
        "dtype": cfg["dtype"],
        "max_model_len": args.max_len,
        "gpu_memory_utilization": 0.85,
        "kv_cache_dtype": args.kv_dtype,
        "enforce_eager": False,
    }
    if cfg["quantization"] is not None:
        model_args["quantization"] = cfg["quantization"]

    eval_kwargs = {}
    if args.chat_template:
        eval_kwargs["apply_chat_template"] = True
        eval_kwargs["fewshot_as_multiturn"] = True

    tag = f"{args.preset}_kv-{args.kv_dtype}" + ("_chat" if args.chat_template else "")
    print(f"\n=== lm-eval | {tag} | tasks={tasks} ===")
    t0 = time.perf_counter()
    res = lm_eval.simple_evaluate(
        model="vllm",
        model_args=model_args,
        tasks=tasks,
        batch_size=int(args.batch_size) if args.batch_size.isdigit() else args.batch_size,
        limit=args.limit,
        confirm_run_unsafe_code=False,
        **eval_kwargs,
    )
    dt = time.perf_counter() - t0

    summary = {
        "preset": args.preset,
        "config": cfg,
        "kv_dtype": args.kv_dtype,
        "chat_template": args.chat_template,
        "tasks": tasks,
        "limit": args.limit,
        "elapsed_s": round(dt, 1),
        "results": res["results"],
    }
    out_path = f"results/eval_{tag}_{'_'.join(tasks)}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n--- Wyniki ({tag}, {dt:.1f}s) ---")
    for task, metrics in res["results"].items():
        clean = {k: round(float(v), 4) for k, v in metrics.items() if isinstance(v, (int, float))}
        print(f"  {task:<24}: {clean}")
    print(f"Zapisano: {out_path}")


if __name__ == "__main__":
    main()
