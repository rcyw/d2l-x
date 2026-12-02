SHELL := /usr/bin/env bash

GPU_HOST ?= d2l-gpu
GPU_REPO_DIR ?= github-projects/rcyw/d2l-x
GPU_LOCAL_PORT ?= 30000
GPU_REMOTE_PORT ?= 30000
GPU_PID_FILE ?= /tmp/d2l-x-sglang-gpu-$(GPU_REMOTE_PORT).pid
SGLANG_GPU_SCRIPT := dev/sglang/scripts/sglang-d2l-gpu-smoke.sh
SGLANG_STUDY_REF := $(shell sed -n 's/^[[:space:]]*study_ref:[[:space:]]*//p' references/sources.yaml | head -1)
SGLANG_STUDY_COMMIT := $(shell sed -n 's/^[[:space:]]*study_commit:[[:space:]]*//p' references/sources.yaml | head -1)
SGLANG_GPU_BASELINE_ARGS := --expected-ref "$(SGLANG_STUDY_REF)" --expected-commit "$(SGLANG_STUDY_COMMIT)"

.PHONY: help setup clean-venv sources-sync sources-status sglang-mac-setup sglang-mac-run sglang-mac-smoke sglang-gpu-preflight sglang-gpu-smoke sglang-gpu-start sglang-gpu-tunnel sglang-gpu-stop math-viz interactive

help:
	@printf "Available targets:\n"
	@printf "  make setup          Create .venv and install dependencies (uv sync)\n"
	@printf "  make clean-venv     Remove .venv\n"
	@printf "  make sources-sync   Clone/pull external source repos\n"
	@printf "  make sources-status Show external source repo status\n"
	@printf "  make sglang-mac-setup Prepare external/sglang macOS MLX env\n"
	@printf "  make sglang-mac-run   Start SGLang macOS MLX server\n"
	@printf "  make sglang-mac-smoke Run SGLang macOS MLX smoke test\n"
	@printf "  make sglang-gpu-preflight Check d2l-gpu SGLang/CUDA environment\n"
	@printf "  make sglang-gpu-smoke Run d2l-gpu SGLang smoke and stop\n"
	@printf "  make sglang-gpu-start Start and keep d2l-gpu SGLang server\n"
	@printf "  make sglang-gpu-tunnel Forward local port to d2l-gpu SGLang\n"
	@printf "  make sglang-gpu-stop Stop the retained, identity-checked server\n"
	@printf "  make math-viz       Start the Math Visualizer (Streamlit app)\n"
	@printf "  make interactive    Open interactive demos index in browser\n"

setup:
	uv sync
	@printf "\nReady. Run commands with:\n  uv run <command>\n\nOr activate the environment:\n  source .venv/bin/activate\n"

clean-venv:
	@rm -rf .venv
	@printf "Removed .venv\n"

sources-sync:
	@scripts/source-sync.sh

sources-status:
	@scripts/source-status.sh

sglang-mac-setup:
	@scripts/sglang-mac-setup.sh

sglang-mac-run:
	@scripts/sglang-mac-run.sh

sglang-mac-smoke:
	@scripts/sglang-mac-run.sh --smoke-test

sglang-gpu-preflight:
	@ssh "$(GPU_HOST)" 'cd "$(GPU_REPO_DIR)" && bash -s -- --repo-dir "$$PWD" --port "$(GPU_REMOTE_PORT)" $(SGLANG_GPU_BASELINE_ARGS) --preflight-only' < "$(SGLANG_GPU_SCRIPT)"

sglang-gpu-smoke:
	@ssh "$(GPU_HOST)" 'cd "$(GPU_REPO_DIR)" && bash -s -- --repo-dir "$$PWD" --port "$(GPU_REMOTE_PORT)" $(SGLANG_GPU_BASELINE_ARGS)' < "$(SGLANG_GPU_SCRIPT)"

sglang-gpu-start:
	@ssh "$(GPU_HOST)" 'cd "$(GPU_REPO_DIR)" && bash -s -- --repo-dir "$$PWD" --port "$(GPU_REMOTE_PORT)" $(SGLANG_GPU_BASELINE_ARGS) --pid-file "$(GPU_PID_FILE)" --keep-server' < "$(SGLANG_GPU_SCRIPT)"

sglang-gpu-tunnel:
	@printf "Forwarding http://127.0.0.1:%s to %s:127.0.0.1:%s (Ctrl-C to stop)\n" "$(GPU_LOCAL_PORT)" "$(GPU_HOST)" "$(GPU_REMOTE_PORT)"
	@ssh -N -L "$(GPU_LOCAL_PORT):127.0.0.1:$(GPU_REMOTE_PORT)" "$(GPU_HOST)"

sglang-gpu-stop:
	@ssh "$(GPU_HOST)" 'cd "$(GPU_REPO_DIR)" && bash -s -- --repo-dir "$$PWD" --port "$(GPU_REMOTE_PORT)" --pid-file "$(GPU_PID_FILE)" --stop-server' < "$(SGLANG_GPU_SCRIPT)"

math-viz:
	@printf "Starting Math Visualizer at http://localhost:8501\n"
	@uv run streamlit run tools/math-viz/app.py \
		--server.headless true

interactive:
	@open interactive/index.html 2>/dev/null || xdg-open interactive/index.html 2>/dev/null || printf "Open interactive/index.html in your browser\n"
