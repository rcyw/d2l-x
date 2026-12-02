#!/usr/bin/env python3
"""Run small, dependency-free SGLang cache and concurrency experiments."""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any


def post_json(base_url: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def flush_cache(base_url: str) -> None:
    request = urllib.request.Request(f"{base_url}/flush_cache", data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=10):
        pass


def generate(base_url: str, prompt: str, max_new_tokens: int) -> dict[str, Any]:
    started = time.perf_counter()
    payload = post_json(
        base_url,
        "/generate",
        {
            "text": prompt,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": max_new_tokens,
                "ignore_eos": True,
            },
        },
    )
    payload["client_latency_s"] = time.perf_counter() - started
    return payload


def cache_experiment(base_url: str) -> None:
    flush_cache(base_url)
    prompt = (
        "SGLang learning note. Shared prefix: continuous batching schedules prefill "
        "and decode requests together; Radix Cache reuses matching KV-cache prefixes. "
        "Question: explain why prefix reuse reduces prefill work in one sentence."
    )
    first = generate(base_url, prompt, 24)
    second = generate(base_url, prompt, 24)

    print("cache_experiment")
    for label, result in (("cold", first), ("warm", second)):
        meta = result["meta_info"]
        print(
            json.dumps(
                {
                    "run": label,
                    "prompt_tokens": meta["prompt_tokens"],
                    "cached_tokens": meta["cached_tokens"],
                    "completion_tokens": meta["completion_tokens"],
                    "server_e2e_latency_s": round(meta["e2e_latency"], 4),
                    "client_latency_s": round(result["client_latency_s"], 4),
                },
                ensure_ascii=False,
            )
        )


def concurrency_experiment(
    base_url: str, concurrency_levels: list[int], max_new_tokens: int
) -> None:
    print("concurrency_experiment")
    for concurrency in concurrency_levels:
        flush_cache(base_url)
        prompts = [
            (
                f"Request {index} of concurrency {concurrency}. Discuss one practical "
                "difference between LLM prefill and decode. Use enough detail to fill "
                "the requested token budget."
            )
            for index in range(concurrency)
        ]
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            results = list(
                executor.map(
                    lambda prompt: generate(base_url, prompt, max_new_tokens), prompts
                )
            )
        wall_time = time.perf_counter() - started
        latencies = [result["client_latency_s"] for result in results]
        output_tokens = sum(
            result["meta_info"]["completion_tokens"] for result in results
        )
        print(
            json.dumps(
                {
                    "concurrency": concurrency,
                    "requests": len(results),
                    "output_tokens": output_tokens,
                    "batch_wall_time_s": round(wall_time, 4),
                    "mean_request_latency_s": round(statistics.mean(latencies), 4),
                    "max_request_latency_s": round(max(latencies), 4),
                    "output_throughput_tok_s": round(output_tokens / wall_time, 2),
                }
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--concurrency", default="1,2,4")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    levels = [int(value) for value in args.concurrency.split(",")]
    if not levels or any(value < 1 for value in levels):
        parser.error("--concurrency must contain positive integers")

    cache_experiment(args.base_url)
    concurrency_experiment(args.base_url, levels, args.max_new_tokens)


if __name__ == "__main__":
    main()
