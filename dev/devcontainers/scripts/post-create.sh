#!/usr/bin/env bash

set -euo pipefail

if [[ -n ${GIT_USER_NAME:-} && -n ${GIT_USER_EMAIL:-} ]]; then
    git config --global user.name "$GIT_USER_NAME"
    git config --global user.email "$GIT_USER_EMAIL"
fi

if [[ ! -f requirements.txt ]]; then
    exit 0
fi

if [[ ${USE_VENV:-true} == true ]]; then
    exec setup-python-env.sh
elif [[ ${USE_UV:-true} == true ]]; then
    index_options=()
    if [[ -n ${PIP_INDEX_URL:-} ]]; then
        index_options+=(--default-index "$PIP_INDEX_URL")
    fi
    exec uv pip install --system "${index_options[@]}" -r requirements.txt
else
    exec python -m pip install -r requirements.txt
fi
