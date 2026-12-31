# gcube 렌더 팜: RTX 5060 여러 대로 프롬프트 영상 만들기

문장을 입력하면 여러 대의 RTX 5060(8GB)이 장면을 나눠 만들고, 조정자가 모아 영상 한 편으로 합칩니다. 3D 장면(Blender) 분산 렌더도 같은 화면에서 됩니다.

| 역할 | 모델 | 라이선스 |
|---|---|---|
| 요청 이해, 장면 구성 (한글·영문) | Qwen3.5 9B | Apache-2.0 |
| 문장 인코더 | UMT5-XXL Q8 | Apache-2.0 |
| 장면 영상 1280x720 | Wan2.2 T2V A14B (140억 x 2개, NVFP4 4비트, 4단계 증류판 LightWan2.2) | Apache-2.0 |
| 디코더 | Wan2.1 VAE (고품질) / LightTAE (빠름) | Apache-2.0 |
| 초당 16장 -> 32장 보간 | RIFE 4.26 heavy | MIT |
| 배경음악 | ACE-Step 1.5 XL turbo | MIT |

## 필요 사양
- GPU: **RTX 50 시리즈 필수** (영상 모델의 4비트 형식 NVFP4를 하드웨어로 계산), VRAM 8GB
- RAM 21GB, 디스크 76GB에서 확인. RAM 12GB 노드도 동작하지만 장면당 5분대로 느리고, 배경음악은 RAM 15GB 이상 노드가 맡습니다. 조정자는 약 56GB를 씁니다
- 처음 실행할 때 조정자는 약 30GB, 작업자는 약 17GB(음악 담당 한 대는 28GB)를 내려받습니다

## 실행 (이미지 python:3.13-slim)
설치와 실행을 `start.sh`가 한 번에 처리합니다. gcube에서는 워크로드의 컨테이너 명령에 넣습니다.

조정자 1대 (포트 8000)
```
bash -c "until timeout 30 python -c 'import sys, urllib.request as u; u.urlretrieve(*sys.argv[1:])' https://raw.githubusercontent.com/yoonchan1998/gcube-lab-samples/main/render-farm/start.sh start.sh; do sleep 5; done; bash start.sh serve"
```
작업자 여러 대 (환경변수 `COORDINATOR`에 조정자의 서비스 주소)
```
bash -c "until timeout 30 python -c 'import sys, urllib.request as u; u.urlretrieve(*sys.argv[1:])' https://raw.githubusercontent.com/yoonchan1998/gcube-lab-samples/main/render-farm/start.sh start.sh; do sleep 5; done; bash start.sh work"
```

주소를 아는 사람은 누구나 쓸 수 있으니, 공개할 때는 양쪽에 같은 `FARM_TOKEN`을 정하세요.
