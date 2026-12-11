# ttt2-nx builder: host tools (cafe-recomp, Python, FFmpeg with libx265, icon conversion).
FROM debian:trixie@sha256:9c6e381421d0f48d1b8133e573f33c185ee16cbf505eda9c4a8a4791b25ea8a6
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      g++ cmake ninja-build libssl-dev zlib1g-dev python3 ffmpeg ca-certificates \
 && rm -rf /var/lib/apt/lists/*
