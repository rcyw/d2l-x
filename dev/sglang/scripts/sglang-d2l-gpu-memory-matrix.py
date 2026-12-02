#!/usr/bin/env python3
"""Measure SGLang memory behavior across mem_fraction_static values."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, TextIO


class GpuMemorySampler:
    def __init__(self, nvidia_smi: str, interval_ms: int = 100) -> None:
        self.command = [
            nvidia_smi,
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
            f"--loop-ms={interval_ms}",
        ]
        self.samples: list[int] = []
        self.process: subprocess.Popen[str] | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> None:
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


def find_nvidia_smi() -> str:
    candidate = shutil.which("nvidia-smi")
    if candidate:
        return candidate
    wsl_candidate = Path("/usr/lib/wsl/lib/nvidia-smi")
    if wsl_candidate.is_file():
        return str(wsl_candidate)
    raise SystemExit("nvidia-smi not found")


def gpu_memory(nvidia_smi: str) -> tuple[int, int]:
    output = subprocess.check_output(
        [
            nvidia_smi,
            "--query-gpu=memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    total, used = (int(value.strip()) for value in output.split(","))
    return total, used


def port_is_open(host: str, port: int) -> bool:
    with socket.socket() as connection:
        connection.settimeout(0.5)
        return connection.connect_ex((host, port)) == 0


def last_float(pattern: str, text: str) -> float | None:
    matches = re.findall(pattern, text)
    return float(matches[-1]) if matches else None


def last_int(pattern: str, text: str) -> int | None:
    matches = re.findall(pattern, text)
    return int(matches[-1]) if matches else None


def parse_server_log(path: Path) -> dict[str, float | int | None]:
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    return {
        "weight_gb": last_float(r"Load weight end\..*?mem usage=([0-9.]+) GB", text),
        "available_after_weight_gb": last_float(
            r"Load weight end\..*?avail mem=([0-9.]+) GB", text
        ),
        "kv_tokens": last_int(r"KV Cache is allocated\. #tokens: ([0-9]+)", text),
        "kv_k_gb": last_float(r"KV Cache is allocated\..*?K size: ([0-9.]+) GB", text),
        "kv_v_gb": last_float(r"KV Cache is allocated\..*?V size: ([0-9.]+) GB", text),
        "available_after_decode_graph_gb": last_float(
            r"Capture cuda graph end\..*?avail mem=([0-9.]+) GB", text
        ),
        "available_after_piecewise_graph_gb": last_float(
            r"Capture piecewise CUDA graph end\..*?avail mem=([0-9.]+) GB", text
        ),
    }


def write_json(path: str | None, payload: dict[str, Any]) -> None:
    if not path:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_fraction(
    args: argparse.Namespace,
    fraction: float,
    nvidia_smi: str,
    total_gpu_mib: int,
    baseline_gpu_mib: int,
) -> dict[str, Any]:
    label = str(fraction).replace(".", "p")
    log_path = Path(f"/tmp/sglang-memory-matrix-{label}.log")
    pid_path = Path(f"/tmp/sglang-memory-matrix-{label}.pid")
    log_path.unlink(missing_ok=True)
    pid_path.unlink(missing_ok=True)

    command = [
        "bash",
        args.smoke_script,
        "--repo-dir",
        args.repo_dir,
        "--port",
        str(args.port),
        "--context-length",
        str(args.context_length),
        "--mem-fraction-static",
        str(fraction),
        "--smoke-max-tokens",
        str(args.max_new_tokens),
        "--smoke-ignore-eos",
        "--suppress-response-text",
        "--request-timeout",
        str(args.request_timeout),
        "--log-file",
        str(log_path),
        "--pid-file",
        str(pid_path),
    ]
    if args.expected_ref or args.expected_commit:
        command.extend(
            [
                "--expected-ref",
                args.expected_ref,
                "--expected-commit",
                args.expected_commit,
            ]
        )

    print(f"\n== mem_fraction_static={fraction} ==", flush=True)
    sampler = GpuMemorySampler(nvidia_smi)
    sampler.start()
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=args.run_timeout)
        completed = subprocess.CompletedProcess(command, process.returncode, output)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            output, _ = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
        completed = subprocess.CompletedProcess(command, 124, output)
    finally:
        elapsed = time.perf_counter() - started
        peak_gpu_mib = sampler.stop()
    print(completed.stdout, end="")

    time.sleep(args.cleanup_wait)
    _, cleanup_gpu_mib = gpu_memory(nvidia_smi)
    metrics = parse_server_log(log_path)
    graph_headroom = metrics["available_after_piecewise_graph_gb"]
    if graph_headroom is None:
        graph_headroom = metrics["available_after_decode_graph_gb"]
    peak_headroom_mib = (
        total_gpu_mib - peak_gpu_mib if peak_gpu_mib is not None else None
    )
    cleanup_ok = cleanup_gpu_mib <= baseline_gpu_mib + args.cleanup_tolerance_mib
    safe = bool(
        completed.returncode == 0
        and graph_headroom is not None
        and graph_headroom >= args.min_graph_headroom_gb
        and peak_headroom_mib is not None
        and peak_headroom_mib >= args.min_peak_headroom_mib
        and cleanup_ok
        and not port_is_open("127.0.0.1", args.port)
    )
    return {
        "mem_fraction_static": fraction,
        "success": completed.returncode == 0,
        "safe": safe,
        "returncode": completed.returncode,
        "elapsed_s": round(elapsed, 4),
        "peak_gpu_mib": peak_gpu_mib,
        "peak_headroom_mib": peak_headroom_mib,
        "cleanup_gpu_mib": cleanup_gpu_mib,
        "cleanup_ok": cleanup_ok,
        "server_log": str(log_path),
        "output_tail": completed.stdout.splitlines()[-20:],
        **metrics,
    }


def print_summary(payload: dict[str, Any], output: TextIO) -> None:
    print("\nmemory_matrix_summary", file=output)
    print(
        "fraction success safe kv_tokens graph_headroom_gb "
        "peak_gpu_mib peak_headroom_mib cleanup_gpu_mib",
        file=output,
    )
    for result in payload["results"]:
        graph_headroom = result["available_after_piecewise_graph_gb"]
        if graph_headroom is None:
            graph_headroom = result["available_after_decode_graph_gb"]
        print(
            result["mem_fraction_static"],
            result["success"],
            result["safe"],
            result["kv_tokens"],
            graph_headroom,
            result["peak_gpu_mib"],
            result["peak_headroom_mib"],
            result["cleanup_gpu_mib"],
            file=output,
        )
    print(
        f"recommended_mem_fraction_static={payload['recommended_mem_fraction_static']}",
        file=output,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", default=str(Path.home() / "github-projects/rcyw/d2l-x"))
    parser.add_argument(
        "--smoke-script",
        default=str(Path(__file__).with_name("sglang-d2l-gpu-smoke.sh")),
    )
    parser.add_argument("--fractions", default="0.5,0.6,0.7")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--request-timeout", type=int, default=180)
    parser.add_argument("--run-timeout", type=int, default=300)
    parser.add_argument("--cleanup-wait", type=float, default=2.0)
    parser.add_argument("--cleanup-tolerance-mib", type=int, default=128)
    parser.add_argument("--min-graph-headroom-gb", type=float, default=0.75)
    parser.add_argument("--min-peak-headroom-mib", type=int, default=768)
    parser.add_argument("--expected-ref", default="")
    parser.add_argument("--expected-commit", default="")
    parser.add_argument("--output")
    args = parser.parse_args()

    fractions = [float(value) for value in args.fractions.split(",")]
    if not fractions or any(not 0 < value < 1 for value in fractions):
        parser.error("--fractions must contain values between 0 and 1")
    if bool(args.expected_ref) != bool(args.expected_commit):
        parser.error("--expected-ref and --expected-commit must be provided together")
    if args.max_new_tokens < 1 or args.port < 1:
        parser.error("--max-new-tokens and --port must be positive")
    if not Path(args.smoke_script).is_file():
        parser.error(f"smoke script not found: {args.smoke_script}")
    if port_is_open("127.0.0.1", args.port):
        parser.error(f"port {args.port} is already in use")

    nvidia_smi = find_nvidia_smi()
    total_gpu_mib, baseline_gpu_mib = gpu_memory(nvidia_smi)
    results = [
        run_fraction(
            args,
            fraction,
            nvidia_smi,
            total_gpu_mib,
            baseline_gpu_mib,
        )
        for fraction in fractions
    ]
    safe_fractions = [
        result["mem_fraction_static"] for result in results if result["safe"]
    ]
    payload = {
        "experiment": "D",
        "gpu_total_mib": total_gpu_mib,
        "baseline_gpu_mib": baseline_gpu_mib,
        "max_new_tokens": args.max_new_tokens,
        "safety_thresholds": {
            "min_graph_headroom_gb": args.min_graph_headroom_gb,
            "min_peak_headroom_mib": args.min_peak_headroom_mib,
            "cleanup_tolerance_mib": args.cleanup_tolerance_mib,
        },
        "recommended_mem_fraction_static": max(safe_fractions, default=None),
        "results": results,
    }
    print_summary(payload, output=sys.stdout)
    write_json(args.output, payload)
    if not safe_fractions:
        raise SystemExit("No memory fraction satisfied the safety thresholds")


if __name__ == "__main__":
    main()
