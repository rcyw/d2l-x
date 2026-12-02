#!/usr/bin/env python3
"""Run repeatable cold/warm SGLang streaming latency and throughput benchmarks."""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


class GpuMemorySampler:
    def __init__(self, interval_ms: int = 100) -> None:
        nvidia_smi = shutil.which("nvidia-smi")
        if not nvidia_smi and Path("/usr/lib/wsl/lib/nvidia-smi").is_file():
            nvidia_smi = "/usr/lib/wsl/lib/nvidia-smi"
        self.command = (
            [
                nvidia_smi,
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                f"--loop-ms={interval_ms}",
            ]
            if nvidia_smi
            else None
        )
        self.samples: list[int] = []
        self.process: subprocess.Popen[str] | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.command is None:
            return
        self.process = subprocess.Popen(
            self.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            try:
                self.samples.append(int(line.strip()))
            except ValueError:
                continue

    def stop(self) -> int | None:
        if self.process is None:
            return None
        self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        if self.thread is not None:
            self.thread.join(timeout=1)
        return max(self.samples) if self.samples else None


def percentile(values: list[float], percent: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def post_json(
    base_url: str, path: str, payload: dict[str, Any], timeout: int
) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def flush_cache(base_url: str, timeout: int) -> None:
    request = urllib.request.Request(f"{base_url}/flush_cache", data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=timeout):
        pass


def chat_payload(model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "ignore_eos": True,
    }


def seed_prompt(base_url: str, model: str, prompt: str, timeout: int) -> dict[str, Any]:
    return post_json(
        base_url,
        "/v1/chat/completions",
        chat_payload(model, prompt, 1),
        timeout,
    )


def stream_chat(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: int,
) -> dict[str, Any]:
    payload = chat_payload(model, prompt, max_tokens)
    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started = time.perf_counter()
    first_token_at: float | None = None
    usage: dict[str, Any] | None = None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                content = choices[0].get("delta", {}).get("content")
                if content and first_token_at is None:
                    first_token_at = time.perf_counter()
    finished = time.perf_counter()

    if first_token_at is None:
        raise RuntimeError("stream ended without a content token")
    if usage is None:
        raise RuntimeError("stream ended without usage; include_usage is required")
    output_tokens = int(usage["completion_tokens"])
    if output_tokens < 1:
        raise RuntimeError(f"invalid completion token count: {output_tokens}")
    ttft = first_token_at - started
    e2e = finished - started
    tpot = (e2e - ttft) / (output_tokens - 1) if output_tokens > 1 else 0.0
    return {
        "prompt_tokens": int(usage["prompt_tokens"]),
        "output_tokens": output_tokens,
        "ttft_s": ttft,
        "tpot_s": tpot,
        "e2e_s": e2e,
        "request_output_tok_s": output_tokens / e2e,
    }


def prompts_for(
    phase: str, round_index: int, concurrency: int, prompt_repeat: int
) -> list[str]:
    detail = (
        "Continuous batching combines active decode requests while admitting new "
        "prefill work. Prefix caching can avoid repeated prefill computation, but "
        "scheduler overhead, KV-cache pressure, and queueing still affect latency."
    )
    body = " ".join(detail for _ in range(prompt_repeat))
    return [
        (
            f"Benchmark {phase} round {round_index:04d} request {index:02d}. "
            f"Use the following fixed context to explain the tradeoffs. {body} "
            "Continue with concrete technical details until the token budget is reached."
        )
        for index in range(concurrency)
    ]


def prepare_cache(
    base_url: str,
    model: str,
    prompts: list[str],
    mode: str,
    timeout: int,
) -> None:
    flush_cache(base_url, timeout)
    if mode == "warm":
        with ThreadPoolExecutor(max_workers=len(prompts)) as executor:
            list(
                executor.map(
                    lambda prompt: seed_prompt(base_url, model, prompt, timeout),
                    prompts,
                )
            )


def run_batch(
    base_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
    timeout: int,
) -> tuple[float, list[dict[str, Any]]]:
    start_barrier = threading.Barrier(len(prompts) + 1)

    def invoke(prompt: str) -> dict[str, Any]:
        start_barrier.wait()
        return stream_chat(base_url, model, prompt, max_tokens, timeout)

    with ThreadPoolExecutor(max_workers=len(prompts)) as executor:
        futures = [executor.submit(invoke, prompt) for prompt in prompts]
        started = time.perf_counter()
        start_barrier.wait()
        results = [future.result() for future in futures]
    return time.perf_counter() - started, results


def benchmark_group(
    args: argparse.Namespace, mode: str, concurrency: int
) -> dict[str, Any]:
    for warmup_index in range(args.warmup_rounds):
        prompts = prompts_for(
            f"warmup-{mode}", warmup_index, concurrency, args.prompt_repeat
        )
        prepare_cache(args.base_url, args.model, prompts, mode, args.timeout)
        run_batch(args.base_url, args.model, prompts, args.max_tokens, args.timeout)

    sampler = GpuMemorySampler()
    sampler.start()
    samples: list[dict[str, Any]] = []
    batch_wall_times: list[float] = []
    batch_throughputs: list[float] = []
    try:
        for round_index in range(args.rounds):
            prompts = prompts_for(mode, round_index, concurrency, args.prompt_repeat)
            prepare_cache(args.base_url, args.model, prompts, mode, args.timeout)
            batch_wall, results = run_batch(
                args.base_url, args.model, prompts, args.max_tokens, args.timeout
            )
            output_tokens = sum(result["output_tokens"] for result in results)
            batch_wall_times.append(batch_wall)
            batch_throughputs.append(output_tokens / batch_wall)
            for request_index, result in enumerate(results):
                samples.append(
                    {
                        "round": round_index,
                        "request": request_index,
                        **result,
                    }
                )
    finally:
        peak_gpu_mib = sampler.stop()

    ttft = [sample["ttft_s"] for sample in samples]
    tpot = [sample["tpot_s"] for sample in samples]
    e2e = [sample["e2e_s"] for sample in samples]
    request_throughput = [sample["request_output_tok_s"] for sample in samples]
    output_tokens = sum(sample["output_tokens"] for sample in samples)
    return {
        "cache_mode": mode,
        "concurrency": concurrency,
        "rounds": args.rounds,
        "requests": len(samples),
        "prompt_tokens_min": min(sample["prompt_tokens"] for sample in samples),
        "prompt_tokens_max": max(sample["prompt_tokens"] for sample in samples),
        "output_tokens": output_tokens,
        "mean_ttft_ms": statistics.mean(ttft) * 1000,
        "p50_ttft_ms": percentile(ttft, 0.50) * 1000,
        "p95_ttft_ms": percentile(ttft, 0.95) * 1000,
        "mean_tpot_ms": statistics.mean(tpot) * 1000,
        "p50_tpot_ms": percentile(tpot, 0.50) * 1000,
        "p95_tpot_ms": percentile(tpot, 0.95) * 1000,
        "mean_e2e_ms": statistics.mean(e2e) * 1000,
        "p50_e2e_ms": percentile(e2e, 0.50) * 1000,
        "p95_e2e_ms": percentile(e2e, 0.95) * 1000,
        "aggregate_output_tok_s": output_tokens / sum(batch_wall_times),
        "p50_batch_output_tok_s": percentile(batch_throughputs, 0.50),
        "p95_batch_output_tok_s": percentile(batch_throughputs, 0.95),
        "mean_request_output_tok_s": statistics.mean(request_throughput),
        "peak_gpu_mib": peak_gpu_mib,
        "samples": samples,
    }


def print_group(group: dict[str, Any]) -> None:
    summary = {
        key: round(value, 3) if isinstance(value, float) else value
        for key, value in group.items()
        if key != "samples"
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--cache-modes", default="cold,warm")
    parser.add_argument("--warmup-rounds", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompt-repeat", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--mem-fraction-static", type=float)
    parser.add_argument("--output")
    args = parser.parse_args()

    concurrency_levels = [int(value) for value in args.concurrency.split(",")]
    cache_modes = args.cache_modes.split(",")
    if not concurrency_levels or any(value < 1 for value in concurrency_levels):
        parser.error("--concurrency must contain positive integers")
    if not cache_modes or any(mode not in {"cold", "warm"} for mode in cache_modes):
        parser.error("--cache-modes must contain cold and/or warm")
    if (
        args.warmup_rounds < 0
        or args.rounds < 1
        or args.max_tokens < 2
        or args.prompt_repeat < 1
    ):
        parser.error(
            "warmups must be non-negative; rounds >= 1; max tokens >= 2; "
            "prompt repeat >= 1"
        )

    groups: list[dict[str, Any]] = []
    for concurrency in concurrency_levels:
        for mode in cache_modes:
            print(f"benchmark cache_mode={mode} concurrency={concurrency}", flush=True)
            group = benchmark_group(args, mode, concurrency)
            print_group(group)
            groups.append(group)

    payload = {
        "experiment": "E",
        "model": args.model,
        "base_url": args.base_url,
        "mem_fraction_static": args.mem_fraction_static,
        "warmup_rounds": args.warmup_rounds,
        "rounds": args.rounds,
        "max_tokens": args.max_tokens,
        "prompt_repeat": args.prompt_repeat,
        "groups": groups,
    }
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
