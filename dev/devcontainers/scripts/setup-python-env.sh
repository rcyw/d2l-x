#!/usr/bin/env bash

set -euo pipefail

requirements_file=${1:-requirements.txt}
venv_path=${2:-.venv}

if [[ ! -x $venv_path/bin/python ]]; then
    python -m venv "$venv_path"
fi

if [[ -f $requirements_file ]]; then
    if [[ ${USE_UV:-true} == true ]]; then
        index_options=()
        if [[ -n ${PIP_INDEX_URL:-} ]]; then
            index_options+=(--default-index "$PIP_INDEX_URL")
        fi
        uv pip install --python "$venv_path/bin/python" "${index_options[@]}" -r "$requirements_file"
    else
        "$venv_path/bin/python" -m pip install -r "$requirements_file"
    fi
fi
