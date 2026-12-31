#!/bin/bash
# gcube 렌더 팜 설치와 실행 (이미지 python:3.13-slim, RTX 50 시리즈)
#   bash start.sh serve                     조정자: 웹 화면(포트 8000) + 자기 GPU로도 작업
#   bash start.sh work https://조정자주소    작업자 (주소는 환경변수 COORDINATOR로 넣어도 된다)
# 웹 화면을 먼저 켜고, 설치와 모델 내려받기는 뒤에서 동시에 한다. 진행 상황은 웹 화면에 나온다.
MODE=$1; export COORDINATOR=${2:-$COORDINATOR}
case "$MODE" in serve|work) ;; *) echo "사용법: bash start.sh serve 또는 bash start.sh work https://조정자주소"; exit 1;; esac
if [ "$MODE" = work ] && [ -z "$COORDINATOR" ]; then echo "조정자 주소를 넣어 주세요: bash start.sh work https://조정자주소"; exit 1; fi
export BASE=${BASE:-https://raw.githubusercontent.com/yoonchan1998/gcube-lab-samples/main/render-farm}
export SETUP_DIR=/app/setup DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 UV_HTTP_TIMEOUT=60 UV_LINK_MODE=copy
mkdir -p $SETUP_DIR && cd /app
say() { echo "[설치] $1"; echo "$1" > $SETUP_DIR/note; }
retry() { until "$@"; do echo "연결이 끊겨 다시 시도합니다: $*" | cut -c1-120; sleep 3; done; }          # 응답 없이 멈춘 연결은 timeout으로 끊고 다시 받는다

fetch='import sys, urllib.request as u
data = u.urlopen(sys.argv[1], timeout=30).read(); open(sys.argv[2], "wb").write(data)'
for f in farm.py ai.py; do retry python -c "$fetch" "$BASE/$f" $f 2>/dev/null; done

system_libs() {                              # Blender가 쓰는 화면 라이브러리. 노드가 막 켜졌을 때는 연결이 자주 끊겨서, 짧게 끊고 데비안 서버와 국내 미러를 번갈아 쓴다
  LIBS="libgl1 libsm6 libice6 libx11-6 libxext6 libxfixes3 libxi6 libxkbcommon0 libxrender1"
  APT="-qq -o Acquire::Retries=2 -o Acquire::http::Timeout=10 -o APT::Update::Error-Mode=any"
  . /etc/os-release; echo "deb [signed-by=/usr/share/keyrings/debian-archive-keyring.gpg] http://mirror.kakao.com/debian $VERSION_CODENAME main" > mirror.list
  for i in $(seq 40); do
    [ $((i % 2)) = 0 ] && FROM="-o Dir::Etc::sourcelist=/app/mirror.list -o Dir::Etc::sourceparts=-" || FROM=""
    timeout 45 apt-get $APT $FROM update && timeout 150 apt-get $APT $FROM install -y --download-only $LIBS >/dev/null && apt-get -qq $FROM install -y $LIBS >/dev/null 2>&1 && return 0
    echo "연결이 끊겨 다시 시도합니다: apt-get"; sleep 2
  done; return 1
}

install() {
  say "Blender 설치 중"
  system_libs & LIBS_JOB=$!
  retry timeout -k 5 60 pip install -q --timeout 10 --no-cache-dir --root-user-action=ignore --disable-pip-version-check uv
  retry timeout -k 5 240 uv pip install -q --system --no-cache bpy==5.3.1 imageio-ffmpeg zstandard; touch $SETUP_DIR/zstd
  ( while kill -0 $LIBS_JOB 2>/dev/null; do sleep 1; done; touch $SETUP_DIR/3d ) &
  say "AI 라이브러리 설치 중"
  echo 'triton ; sys_platform == "never"' > skip.txt          # 이 데모에서 쓰지 않는 188MB
  CUDA=$(nvidia-smi 2>/dev/null | grep -oE 'CUDA[A-Za-z ]*Version *: *[0-9]+' | grep -oE '[0-9]+$' | head -1)
  if [ "${CUDA:-13}" -ge 13 ]; then retry timeout -k 5 2400 uv pip install -q --system --no-cache --override skip.txt torch==2.11.0
  else retry timeout -k 5 2400 uv pip install -q --system --no-cache --override skip.txt torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128; fi
  retry timeout -k 5 900 uv pip install -q --system --no-cache --override skip.txt diffusers==0.44.0 transformers==5.27.1 accelerate gguf comfy-kitchen nvidia-cublas
  touch $SETUP_DIR/ai; say "설치 완료"
}
[ -f $SETUP_DIR/ai ] || install &
exec python farm.py "$MODE"
