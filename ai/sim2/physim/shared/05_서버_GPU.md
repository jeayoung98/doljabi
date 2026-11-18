# 05. 서버와 GPU

## 어디서 돌리나

**무거운 계산은 노트북이 아니라 Jupyter 서버에서 돌려요.** 서버가 넉넉해요.

| 항목 | 값 |
|---|---|
| 서버 | 공용 JupyterHub(TLJH) `jupyter12`, 사용자 `j-k15a203` |
| 권한 | 관리자 권한 없음 |
| 기본 파이썬 | 3.12.6 |
| CPU | 256코어 (다른 사용자와 같이 씀, 개인 한도는 모름) |
| GPU | NVIDIA H200 8장, 장당 141 GB, 다른 사용자와 같이 씀 |

## 콘솔(터미널)은 세션마다 하나

주하님이 정했어요(11/12). 각 세션은 브라우저로 Jupyter에 들어가 **자기 터미널 하나만** 써요. 다른 터미널에는 글자를 넣지 않아요.

| 누가 | 터미널 | 프롬프트 앞 이름표 | 주소 끝 | 폴더 |
|---|---|---|---|---|
| 1 MyoFullBody | Terminal 4 | `[SIM1-myo]` | `terminals/4` | `~/myosim` (`.venv` 켜짐) |
| 2 캡슐 | Terminal 8 | `[SIM2-capsule]` | `terminals/8` | `~` (서버에 2번 폴더는 아직 없음) |
| 3 Isaac Lab | Terminal 5 | `[SIM3-isaac]` | `terminals/5` | `~/isaacclimb` (`.venv` 켜짐) |
| 총괄 | Terminal 7 | `[COORD]` | `terminals/7` | `~` |

- 주소는 `http://<서버>/user/k15a203/terminals/<번호>`예요. 왼쪽 "Running Terminals and Kernels"에서 `terminals/<번호>`를 눌러도 열려요.
- **명령을 넣기 전에 프롬프트 앞 이름표가 자기 것인지 봐요.** Jupyter는 터미널 이름을 바꿀 수 없어서, 이름표는 셸 프롬프트(`PS1`)에 붙였어요. 터미널을 새로 만들면 이름표가 없어요.
- 터미널 1, 2, 3, 6은 다른 작업(홀드 3D, 스켈레톤 추출) 것이에요. 건드리지 않아요.
- 터미널이 죽어서 새로 만들어야 하면 주하님께 말하고, 이 표를 고쳐 달라고 해요.

## GPU는 3번 (1번, 3번 시뮬이 같이 씀)

주하님이 정했어요(11/12 오전 10시 반). 완전히 빈 GPU가 3번 하나뿐이어서 이렇게 했어요.

| 시뮬 | GPU |
|---|---|
| 1 MyoFullBody | **3** |
| 2 캡슐 | **안 씀** (CPU로만 돌아요) |
| 3 Isaac Lab | **3** |

터미널:

```bash
CUDA_VISIBLE_DEVICES=3 python 스크립트.py
```

노트북은 맨 첫 셀:

```python
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "3"
```

- 이렇게 가리면 프로그램 안에서는 `cuda:0`으로 보여요. 정상이에요.
- **3번 한 장(141 GB)을 1번 시뮬, 3번 시뮬, 스켈레톤 추출(04 문서)이 나눠 써요.** 크게 돌리기 전에 확인해요.

```bash
nvidia-smi -i 3
```

### 다른 GPU는 누가 쓰나 (11/12 10:16 확인)

| GPU | 사용률 | 메모리 | 쓰는 계정 |
|---|---|---|---|
| 0 | 89% | 19 GB | j-k15a503 |
| 1 | 98% | 19 GB | j-k15a503 |
| 2 | 88% | 19 GB | j-k15a503 |
| **3** | **0%** | **0 GB** | **없음** |
| 4 | 99% | 4 GB | j-k15a205 (학습 5개) |
| 5 | 0% | 85 GB | j-k15a305 (vLLM 71 GB, STT, TTS 서버. 3일째 떠 있음) |
| 6 | 99% | 68 GB | j-k15a307, j-k15a407, j-k15a404 (프로세스 17개) |
| 7 | 94% | 20 GB | j-k15a503 |

그 순간의 값이에요. 다시 볼 때는 `nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv`를 돌려요.

### 서버 드라이버는 CUDA 12.8

PyPI의 최신 Warp, PyTorch는 CUDA 13용이라 그대로 깔면 GPU가 안 잡혀요. 1번은 Warp에서, 3번은 PyTorch에서 같은 문제를 만났어요(`The NVIDIA driver on your system is too old (found version 12080)`). CUDA 12용 빌드를 깔아야 해요.

## 시뮬별 폴더와 환경

서로 다른 폴더와 다른 가상환경을 써요. 패키지 버전이 부딪히지 않게 하려는 거예요.

| 시뮬 | 서버 폴더 | 가상환경 | 커널 이름 | 상태 (11/12) |
|---|---|---|---|---|
| 1 MyoFullBody | `~/myosim` | `~/myosim/.venv` | `myosim` | 가상환경까지 만듦. 패키지 설치와 GPU 확인은 결과를 못 봤어요 |
| 2 캡슐 | 서버에 아직 없음 | 노트북 `climb-exp_code_20261023/climb-exp/.venv` (Python 3.11, mujoco 3.17, scipy, osqp) | | 노트북 CPU에서 돌아요 |
| 3 Isaac Lab | `~/isaacclimb` (예정) | 예정 | 예정 | Isaac Lab이 이 서버에 깔리는지 확인 안 함 |

다른 프로젝트 폴더(`~/climb-exp`, `~/pose_cmp`, `~/datasets`)는 건드리지 않아요.

## 1번 시뮬 설치 명령 (참고)

```bash
cd ~/myosim && source .venv/bin/activate
```

```bash
pip install -U pip mujoco musclemimic-models mujoco-warp ipykernel
```

```bash
python -m ipykernel install --user --name myosim --display-name "myosim"
```

```bash
python -c "import musclemimic_models as mm; m,d=mm.load('myofullbody'); print('joints',m.njnt,'muscles',m.nu)"
```

`joints 123 muscles 416` 근처가 나오면 정상이에요. 문서를 보고 쓴 명령이고, 서버에서 끝까지 돌아간 결과는 아직 못 봤어요.

## 코드를 서버로 올리기

- `climb-exp_code_20261023/climb-exp/scripts/push_to_jupyter.py`를 써요. 먼저 dry run을 하고 `--apply`로 올려요.
- 서버에서만 바뀐 파일을 덮어쓰게 되면 주하님께 먼저 물어요.
- 브라우저로 큰 파일을 올리면 잘려요. 130 MB쯤으로 나눠 올리고 바이트 수를 확인해요.
- 접속 정보는 주하님이 만든 파일에서 스크립트가 읽어요. 세션이 그 파일을 열거나 비밀번호를 대신 입력하지 않아요.

## 속도 참고

- 2번 시뮬: 동작 하나 약 20초(노트북 CPU). 후보끼리 독립이라 프로세스로 나눠 돌려요.
- 같은 날에도 실행 시간이 2~3배 흔들렸어요. 속도는 시간이 아니라 계산 횟수로 비교해요.
- 재영님 README: 홀드 150개를 충돌에 넣으면 MJX 컴파일이 3분 반 넘게 안 끝났어요.
