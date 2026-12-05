ARG VARIANT=3.11-bookworm
FROM mcr.microsoft.com/devcontainers/python:${VARIANT} AS python

RUN python -m pip install --no-cache-dir uv

ARG DEBIAN_MIRROR=https://mirrors.aliyun.com/debian
RUN sed -i.bak \
    -e "s|http://deb.debian.org/debian-security|${DEBIAN_MIRROR}-security|g" \
    -e "s|http://deb.debian.org/debian|${DEBIAN_MIRROR}|g" \
    /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends git vim wget curl \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
    PIP_TRUSTED_HOST=mirrors.aliyun.com \
    USE_VENV=true \
    USE_UV=true

COPY --chmod=755 scripts/post-create.sh scripts/setup-python-env.sh /usr/local/bin/

FROM python AS pytorch

RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision torchaudio

ENV USE_VENV=false \
    USE_UV=false
