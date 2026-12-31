#!/bin/bash
# gcube 렌더 팜 설치와 실행 (이미지 python:3.13-slim, RTX 50 시리즈)
#   bash start.sh serve    조정자: 웹 화면(포트 8000) + 자기 GPU로도 작업
#   bash start.sh work     작업자: 환경변수 COORDINATOR 에 조정자 주소가 필요
set -e
MODE=$1
case "$MODE" in serve|work) ;; *) echo "사용법: bash start.sh serve 또는 bash start.sh work"; exit 1;; esac
if [ "$MODE" = work ] && [ -z "$COORDINATOR" ]; then echo "환경변수 COORDINATOR에 조정자 주소를 넣어 주세요"; exit 1; fi
BASE=${BASE:-https://raw.githubusercontent.com/yoonchan1998/gcube-lab-samples/main/render-farm}
export DEBIAN_FRONTEND=noninteractive PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "다시 시도 $i: $1"; sleep 5; done; return 1; }

mkdir -p /app && cd /app
echo "[1/4] 시스템 라이브러리"
LIBS="zstd libgl1 libsm6 libice6 libx11-6 libxext6 libxfixes3 libxi6 libxkbcommon0 libxrender1"
APT="-qq -o Acquire::Retries=2 -o Acquire::http::Timeout=10 -o APT::Update::Error-Mode=any"
for i in $(seq 10); do                       # 데비안 서버 연결이 불안정하면 미러를 번갈아 쓴다
  timeout 180 apt-get $APT update && timeout 300 apt-get $APT install -y --download-only $LIBS && break
  [ $((i % 2)) = 1 ] && M=mirror.kakao.com || M=deb.debian.org
  echo "다시 시도 $i: $M"; sed -i -E "s#http://[^/]+/#http://$M/#" /etc/apt/sources.list.d/*.sources
done
apt-get -qq install -y $LIBS >/dev/null 2>&1 || { echo "시스템 라이브러리 설치 실패"; exit 1; }
echo "[2/4] PyTorch"
retry pip install -q --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
echo "[3/4] Blender와 AI 라이브러리"
retry pip install -q --no-cache-dir bpy==5.3.1 imageio-ffmpeg diffusers==0.44.0 transformers==5.27.1 accelerate gguf comfy-kitchen nvidia-cublas
echo "[4/4] 코드 내려받기"
for f in farm.py ai.py; do retry python -c 'import sys, urllib.request as u; open(sys.argv[2], "wb").write(u.urlopen(sys.argv[1], timeout=30).read())' "$BASE/$f" $f; done
exec python farm.py "$MODE"
