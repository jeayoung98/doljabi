# sim — A벽 MuJoCo 장면·등반자 모델·H200 MJX

다음 자세 추천의 후보 자세를 3D 물리로 판정하기 위한 MuJoCo 장면. Jira: S15P31A203-316
좌표 정합·홀드 ID 는 [../wallmesh](../wallmesh/README.md) (S15P31A203-315).

데이터·생성물(메시, xml)은 커밋하지 않는다. `<aligned>` = `analysis/incoming/1102_a벽/aligned`.

```bash
pip install mujoco trimesh scipy numpy matplotlib networkx pillow coacd
python -I hold_sources.py <aligned> <wallmesh_1102> hold_sources.json   # 홀드마다 메시 소스별 점 밀도·윤곽 덮임
python -I panel_outline.py <aligned> panel_outline.json                 # 판마다 실제 벽 표면 영역 (선택)
python -I build_scene.py <aligned> <wallmesh_1102> hold_sources.json a1102 [panel_outline.json]   # a1102/wall_A1102.xml, meshes/, holds_meta.json
python -I check_wall.py a1102                              # 충돌 조각이 보이는 메시를 얼마나 따라가나(fill), 렌더
python -I climber.py M 1.72 61 a1102/climber_M.xml 1.73    # 이름 키(m) 몸무게(kg) 출력 [윙스팬(m) 상체배율 하체배율]
python -I check_scene.py a1102/scene_M.xml a1102/front.png
python check_climber.py                                    # 윙스팬·벌림 방향·근력 배율 자체 점검 → OK
```

`scene_M.xml` 은 두 파일을 묶기만 한다:

```xml
<mujoco model="A1102_M">
  <include file="wall_A1102.xml"/>
  <include file="climber_M.xml"/>
</mujoco>
```

## 장면

- 좌표: sim = wall_frame 의 (x, −z, y − floor_y), m. 바닥 z=0, 벽 밖이 −y.
- 벽: wall_frame 패널 4장을 2 cm 두께 판으로.
- 홀드: holds_3d id 마다 보이는 메시 + 충돌용 볼록 조각. 형상 소스는 윤곽을 60% 이상 덮는 것 중 해상도가 가장 좋은 것
  (홀드 스캔 1.5·3.7 mm > 비디오 메시 13 mm > Polycam 25 mm). 표면을 윤곽으로 잘라 판까지 막은 닫힌 메시를 CoACD 로 볼록 조각 여러 개로 쪼갠다 (저그 안쪽 오목함 유지).
  - 덮는 소스가 없으면 윤곽 + 돌출 높이로 만든 뿔대 (`holds_meta.json` 의 `synthetic_shape`).
  - 의심: holds_3d 89(바닥 높이의 볼륨), 29(돌출 −9 cm) — 매트·바닥 오검출로 추정.

## 등반자

- 캡슐 몸, 분절 길이 = 키 비율(Drillis & Contini), 질량 = 몸무게 비율(Winter).
- 팔은 손끝 스팬(어깨폭 + 양팔)이 윙스팬이 되게 줄인다. Drillis 팔 비율 그대로면 스팬이 1.14 × 키라 리치가 13% 과대.
- 경첩 27개 + 관절별 토크 모터. 토크 상한은 문헌 대략값 (`climber.py` 의 `TAU`) × 상체(어깨·팔꿈치·손목)·하체(고관절·무릎·발목) 근력 배율. 허리는 배율 없음.
- 손 `grip*`, 발끝 `toe*` site. 몸끼리는 충돌 안 함.
- M 172 cm·61 kg·윙스팬 173. W 162 cm·윙스팬 165, 몸무게 모름 (임시 55 kg). 근력 배율은 둘 다 측정 전이라 1.

- 충돌: 홀드(contype 4)는 손·발(conaffinity 5)과만 부딪힌다. 벽 판·바닥은 몸 전체와.

## H200 (JupyterHub)

공용 서버라 **3번 GPU만** 쓴다: 항상 `CUDA_VISIBLE_DEVICES=3`. JAX 는 `XLA_PYTHON_CLIENT_PREALLOCATE=false` 로 메모리를 미리 잡지 않게.

```bash
python -m venv .venv && .venv/bin/pip install mujoco mujoco-mjx "jax[cuda12]" mujoco-warp
# 서버 드라이버가 CUDA 12.8 이라 PyPI warp-lang(CUDA 13)은 GPU 를 못 잡는다 → cu12 빌드로 교체
.venv/bin/pip install --force-reinstall --no-deps "https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl"
CUDA_VISIBLE_DEVICES=3 python warp_check.py a1102/scene_M.xml 4096        # MuJoCo Warp
CUDA_VISIBLE_DEVICES=3 python h200_mjx_check.py a1102/scene_M.xml 4096    # MJX(JAX)
```

11/03 첫 측정: 홀드 150개를 충돌에 넣은 장면은 MJX 컴파일이 3분 반 넘게 끝나지 않았다.
홀드를 충돌에서 뺀 장면(벽 판·바닥만)도 MJX 로 4096×500 step 이 4분 넘게 끝나지 않아 멈췄다.
그래서 판정은 홀드 메시 충돌 대신 손발을 홀드 점에 거는 구속으로 하고, 엔진은 MuJoCo Warp 로 간다.
