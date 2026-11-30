import argparse
import concurrent.futures
import json
import time
import urllib.request


def one_req(url: str, model: str, system: str, user: str, max_tokens: int, temperature: float):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read())
    dt = time.monotonic() - t0
    usage = d.get("usage", {})
    text = d["choices"][0]["message"].get("content") or ""
    return {
        "dt": dt,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "finish_reason": d["choices"][0].get("finish_reason"),
        "sample": text[:200],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", required=True, help="Served model path/name (same as --model-path).")
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--shared-prefix-words", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    system = "You are a helpful e-commerce product listing expert. Write clear, accurate, structured product descriptions."
    if args.shared_prefix_words > 0:
        system = system + "\n" + ("Follow Amazon style guidelines strictly: accurate specs, concise bullets, no hype. " * (args.shared_prefix_words // 12))

    # Warm up prefix cache once if shared prefix is enabled
    if args.shared_prefix_words > 0:
        r0 = one_req(args.url, args.model, system, "Warmup item #0: 14-inch laptop with 16GB RAM and 512GB SSD.", 16, 0.0)
        print(f"Warmup done: prompt_tokens={r0['prompt_tokens']} dt={r0['dt']:.2f}s", flush=True)

    users = [
        f"Item #{i}: Write a detailed product title, 5 bullet points, and a technical specification summary for a {13 + (i % 5)}-inch laptop with {16 * (1 + (i % 4))}GB RAM, {256 * (1 + (i % 4))}GB NVMe SSD, model code ZQ-{1000+i}, color {['Silver','Black','Blue','Gray'][i%4]}."
        for i in range(args.concurrency)
    ]

    t_start = time.monotonic()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(one_req, args.url, args.model, system, u, args.max_tokens, args.temperature) for u in users]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
    t_wall = time.monotonic() - t_start

    tot_out = sum(r["completion_tokens"] for r in results)
    tot_in = sum(r["prompt_tokens"] for r in results)
    avg_dt = sum(r["dt"] for r in results) / len(results)
    print(f"\n=== Concurrency={args.concurrency} max_tokens={args.max_tokens} ===")
    print(f"Wall time: {t_wall:.2f}s | Avg req latency: {avg_dt:.2f}s")
    print(f"Total prompt tokens: {tot_in} | Total completion tokens: {tot_out}")
    print(f"Aggregate OUTPUT throughput: {tot_out / t_wall:.1f} tok/s")
    print(f"Aggregate TOTAL throughput : {(tot_in + tot_out) / t_wall:.1f} tok/s")
    print(f"Sample output[0]: {results[0]['sample']!r}")


if __name__ == "__main__":
    main()
