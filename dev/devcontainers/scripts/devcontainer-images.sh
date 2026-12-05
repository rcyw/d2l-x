#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'HELP'
Usage: devcontainer-images.sh {build|smoke|shell} {python|pytorch} [OPTIONS]
  build  Build the selected image.
  smoke  Build the image and verify its example in a disposable container.
  shell  Build the image and open an interactive Bash session.
  --tag, -t TAG          Image tag (default: latest).
  --variant, -v VARIANT  Base Python variant (default: 3.11-bookworm).
HELP
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi

if [[ $# -lt 2 ]]; then
    usage >&2
    exit 2
fi

action=$1
target=$2
shift 2

case "$action" in
    build|smoke|shell) ;;
    *) usage >&2; exit 2 ;;
esac
case "$target" in
    python|pytorch) ;;
    *) usage >&2; exit 2 ;;
esac

tag=latest
variant=3.11-bookworm
while [[ $# -gt 0 ]]; do
    if [[ -z ${2:-} || $2 == -* ]]; then
        usage >&2
        exit 2
    fi
    case "$1" in
        --tag|-t) tag=$2 ;;
        --variant|-v) variant=$2 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift 2
done

if ! command -v docker >/dev/null; then
    printf 'Docker is required.\n' >&2
    exit 1
fi

context=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
image="d2l-x-devcontainer-$target:$tag"

docker build --target "$target" --tag "$image" --build-arg "VARIANT=$variant" "$context"

case "$action" in
    smoke)
        (
            cd "$context/examples/$target"
            tar -cf - -- ./*.py requirements.txt
        ) | docker run --rm -i --user vscode --workdir /tmp "$image" bash -euc '
            cd "$(mktemp -d)"
            tar -xf -
            uv --version
            post-create.sh
            if [[ $1 == pytorch ]]; then
                python -c "import matplotlib, pandas, seaborn, sklearn, torch, torchaudio, torchvision; assert torch.version.cuda is None"
                python torch_example.py
            else
                .venv/bin/python -c "from requests import Request; assert Request(\"GET\", \"https://example.com\").prepare().method == \"GET\""
            fi
            printf "%s smoke passed.\n" "$1"
            ' smoke "$target"
        ;;
    shell)
        docker run --rm -it --user vscode --workdir /home/vscode "$image" bash
        ;;
esac
