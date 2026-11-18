# climb3d — 정면+측면 두 대 촬영 → 3D 스켈레톤·골반-벽 거리

Jira: S15P31A203-343. 11/02 촬영(삼성 정면 `.mp4` + 아이폰 측면 `.MOV`, 삼각대 동시 촬영) 16쌍을 3D로 복원한다.
영상·포즈·`groups.json`(쌍별 사람·키·윙스팬)·결과 json 은 커밋하지 않는다.

```bash
pip install numpy scipy opencv-python imageio-ffmpeg ultralytics
python meta.py <videos> sheets > meta.jsonl          # 영상 길이·해상도·촬영 시각 + 영상별 프레임 6장
python sync.py <videos> pairs.txt                    # 쌍별 오디오 상호상관 오프셋 (pairs.txt: 한 줄에 "<삼성> <아이폰>")
python pose2d.py <videos> pose groups.json           # YOLO pose 추적, 두 카메라 모두 1080x1920 세로로 맞춤 → pose/<clip>.npz
python people.py <videos> pose people.jpg            # 쌍별 등반자 크롭 시트 (사람 이름 붙이기용)
python plate.py <videos> plates groups.json          # 프레임 중앙값으로 등반자를 지운 벽 사진
python calib.py pose out3d groups.json [--f=1500,1500] [<삼성 clip> ...]   # 등반자 선택·동기화·초점거리/상대자세 추정·삼각측량 → out3d/<clip>.json
python build.py out3d viewer.tpl.html viewer.html    # three.js 를 넣은 오프라인 뷰어 한 파일
```

`meta.py`·`people.py`·`calib.py` 는 현재 폴더의 `meta.jsonl` 을 읽는다.

`groups.json` 은 쌍마다 `samsung`, `iphone`, `offset`(sync.py), `wall`, `person`, `height`(m), `wingspan`(m) 을 담은 목록이다.

`build.py` 는 `vendor/three.module.js`, `vendor/OrbitControls.js` (three.js r160) 를 읽는다. 외부 라이브러리라 커밋하지 않았으니 three.js r160 배포본에서 받아 넣는다.

## 방법과 한계

- 스케일: 어깨-골반-무릎-발목 사슬 중앙값 = 0.779 × 키 (Drillis). 윙스팬 검산은 실제 대비 중앙값 1.04배.
- 골반-벽 거리: 정지한 손 점과 발목으로 맞춘 평면 기준 (엔진의 `z_hip` 과 같은 정의).
- 중력은 몸통 방향으로 잡아서 벽 기울기는 믿기 어렵다. 발끝 대신 발목을 쓴다.
- 초점거리를 1500 으로 고정한 2차 세션 벽 H·I 는 골반-벽 거리가 0 이하로 나와 쓰지 않는다.
