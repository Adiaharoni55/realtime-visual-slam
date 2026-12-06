# syntax=docker/dockerfile:1
#
# Reproduce the evaluation with one command, without installing vcpkg, Ceres or OpenCV:
#
#   docker build -t rtvm .
#   docker run --rm -v "$PWD/data:/data" -v "$PWD/models:/models" -v "$PWD/output:/output" rtvm fr2_desk
#
# Two stages: "build" compiles everything (big: compiler, vcpkg, sources), and the final stage
# gets only the programs, ONNX Runtime's library, the configs, the scripts and evo.
# The data (TUM license, size) and the models (vocabulary, ONNX file) are mounted, never baked in.

# ---------------------------------------------------------------------------------------------
FROM ubuntu:24.04 AS build

ARG DEBIAN_FRONTEND=noninteractive
# The toolchain the Linux CI uses, plus what vcpkg's ports need on a bare image
# (python3-venv for vcpkg-get-python-packages, nasm for libjpeg-turbo).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git curl ca-certificates zip unzip tar pkg-config \
        python3 python3-venv nasm \
    && rm -rf /var/lib/apt/lists/*

# vcpkg at the commit vcpkg.json's builtin-baseline names: the same library versions as CI.
# VCPKG_FORCE_SYSTEM_BINARIES: on ARM Linux vcpkg can't download its own CMake/Ninja, so it uses
# the ones installed above (harmless on x86).
ARG VCPKG_COMMIT=e456309491fd875487bf02b8a0dca76c1b1b00cc
ENV VCPKG_ROOT=/opt/vcpkg \
    VCPKG_FORCE_SYSTEM_BINARIES=1 \
    VCPKG_DISABLE_METRICS=1
RUN git init -q "$VCPKG_ROOT" && cd "$VCPKG_ROOT" \
    && git remote add origin https://github.com/microsoft/vcpkg.git \
    && git fetch -q --depth 1 origin "$VCPKG_COMMIT" && git checkout -q FETCH_HEAD \
    && ./bootstrap-vcpkg.sh -disableMetrics

WORKDIR /src
COPY . .

# The first build compiles OpenCV and Ceres from source (30-60 min). vcpkg keeps the built
# libraries in its binary cache (~/.cache/vcpkg/archives); the cache mount keeps that folder
# between builds, so after a code change the libraries are restored, not rebuilt.
# The unit tests run here too: an image whose tests fail is never produced.
RUN --mount=type=cache,target=/root/.cache/vcpkg \
    cmake --preset release \
    && cmake --build --preset release \
    && ctest --test-dir build/release --output-on-failure

# Collect what the runtime stage needs: the programs and every shared library they load from the
# build tree (ONNX Runtime, and DBoW2, which vcpkg builds as a .so on Linux; the other vcpkg
# libraries are static). ldd lists the libraries each program resolved: the ones under /src are
# ours to copy (the right architecture, x64 or arm64); the rest come with Ubuntu.
RUN mkdir -p /opt/rtvm/bin /opt/rtvm/lib \
    && cp build/release/rtvm_run_vo build/release/rtvm_export_cloud \
          build/release/rtvm_train_vocab build/release/rtvm_convert_vocab \
          build/release/rtvm_segment_demo /opt/rtvm/bin/ \
    && ldd /opt/rtvm/bin/* | awk '$3 ~ /^\/src\// {print $3}' | sort -u \
       | xargs -I{} cp -L {} /opt/rtvm/lib/ \
    && strip /opt/rtvm/bin/* /opt/rtvm/lib/* \
    && ls -lh /opt/rtvm/lib

# ---------------------------------------------------------------------------------------------
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
# Python only for evo (ATE). No PyTorch: it's gigabytes, and only the model export needs it.
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir evo

COPY --from=build /opt/rtvm /opt/rtvm
COPY configs /opt/rtvm/configs
COPY scripts /opt/rtvm/scripts

ENV PATH=/opt/rtvm/bin:/opt/venv/bin:$PATH \
    LD_LIBRARY_PATH=/opt/rtvm/lib \
    MPLBACKEND=Agg \
    RTVM_BIN=/opt/rtvm/bin \
    RTVM_CONFIGS=/opt/rtvm/configs \
    RTVM_DATA=/data \
    RTVM_MODELS=/models

# Fail the image build if any program is missing a shared library.
RUN ! ldd /opt/rtvm/bin/* | grep "not found"

# rtvm_run_vo writes to ./output: working in / makes that the mounted /output.
WORKDIR /
ENTRYPOINT ["/opt/rtvm/scripts/reproduce.sh"]
CMD ["fr2_desk"]
