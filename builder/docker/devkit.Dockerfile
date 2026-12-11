# ttt2-nx builder: the pinned devkitA64 toolchain (libnx, deko3d, FFmpeg nvtegra portlibs) plus the two host
# packages the Switch build and the shader tools need.
FROM devkitpro/devkita64@sha256:1fc388c3a0d34bd2045a6dadcb1020e069d5f876a187fd705de14b4440c00282
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ninja-build zlib1g-dev \
 && rm -rf /var/lib/apt/lists/*
