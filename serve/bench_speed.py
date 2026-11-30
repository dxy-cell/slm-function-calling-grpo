import argparse
import json
import statistics
import time
from openai import OpenAI
from tqdm import tqdm


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def main():
    parser = argparse.ArgumentParser(description="Benchmark TTFT & Throughput on llama-server / vLLM")
    parser.add_argument("--api_base", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--api_key", type=str, default="EMPTY")
    parser.add_argument("--model", type=str, default="local-gguf")
    parser.add_argument("--test_file", type=str, default="data/processed/test.jsonl")
    parser.add_argument("--num_samples", type=int, default=50)
    parser.add_argument("--max_tokens", type=int, default=512)
    args = parser.parse_args()

    with open(args.test_file, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()][: args.num_samples]

    client = OpenAI(base_url=args.api_base, api_key=args.api_key)

    ttfts = []
    latencies = []
    total_chunks = 0
    wall_start = time.perf_counter()

    # 预热 2 次
    for item in samples[:2]:
        client.chat.completions.create(
            model=args.model, messages=item["prompt"], max_tokens=64, temperature=0.0
        )

    for item in tqdm(samples, desc="Benchmarking latency & throughput"):
        t0 = time.perf_counter()
        first_token_time = None
        chunks = 0

        stream = client.chat.completions.create(
            model=args.model,
            messages=item["prompt"],
            max_tokens=args.max_tokens,
            temperature=0.0,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                chunks += 1

        t1 = time.perf_counter()
        latencies.append(t1 - t0)
        if first_token_time is not None:
            ttfts.append(first_token_time - t0)
        total_chunks += chunks

    total_wall = time.perf_counter() - wall_start
    print("\n=== Serving Speed Benchmark ===")
    print(f"Samples tested       : {len(samples)}")
    print(f"Mean TTFT (s)        : {statistics.mean(ttfts):.3f}" if ttfts else "Mean TTFT: N/A")
    print(f"P95 TTFT (s)         : {percentile(ttfts, 95):.3f}" if ttfts else "P95 TTFT: N/A")
    print(f"Mean E2E Latency (s) : {statistics.mean(latencies):.3f}")
    print(f"P95 E2E Latency (s)  : {percentile(latencies, 95):.3f}")
    print(f"Approx Throughput    : {total_chunks / total_wall:.2f} chunks/s (streaming tokens/s)")


if __name__ == "__main__":
    main()
