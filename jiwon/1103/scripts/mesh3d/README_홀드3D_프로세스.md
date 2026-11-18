# 홀드 3D 모델링 프로세스 (폴리캠 + 사진·영상 + Blender)

암장 벽 하나를 찍어서 **실제 cm 크기의 3D 벽 + 홀드별 돌출 cm**를 만들고, Blender로 다듬어 다음 자세 추천(다자추)에 넘기기까지의 전 과정이다.
처음 하는 사람이 이 문서만 보고 따라 할 수 있게 썼다. `[사람]`은 사람이 판단·작업하는 단계이고, 나머지는 명령 한 줄이다.

| 단계 | 내용 | 누가 | 걸리는 시간 (참고) |
|---|---|---|---|
| 0 | 준비 (설치) | 사람 | 처음 1회 30분 |
| 1 | 현장 촬영 | **사람** | 벽 하나 40분~1시간 |
| 2 | 사진·영상 정리 | 자동 | 1분 |
| 3 | 3D 복원 (COLMAP) | 자동 | 노트북 30~70분 / 서버 15분 |
| 4 | cm 맞추기 (폴리캠) | 자동 | 2분 |
| 5 | 영상 3D를 사진 3D에 합치기 | 자동 | 5분 |
| 6 | 홀드 분리 + **검수** + cm 측정 | 자동 + **사람** | 15분 + 검수 5분 |
| 7 | 표면 메시 (빈 곳 메움) | 자동 | 5분 |
| 8 | 시각화 (뷰어·GIF) | 자동 | 5분 |
| 9 | Blender용 내보내기 | 자동 | 3분 |
| 10 | Blender에서 다듬기 | **사람** | 30분~1시간 |

---

## 0. 준비 (처음 한 번)

**장비**
- LiDAR 있는 아이폰 Pro 1대 (폴리캠 앱)
- 사진·영상용 폰 1대 (아무 폰이나 가능)
- (선택) 셀카봉

**프로그램** (Windows 기준. 경로는 노트북 예시)
| 프로그램 | 받는 곳 | 비고 |
|---|---|---|
| Python 환경 | conda env (`computer_vision`) | `pip install open3d trimesh opencv-python scipy matplotlib pillow torch torchvision` |
| COLMAP 4.x **CUDA 빌드** | github.com/colmap/colmap/releases → `colmap-x64-windows-cuda.zip` | 풀어서 `C:/Users/SSAFY/tools/colmap/`. 다른 경로면 `export COLMAP=<경로>/COLMAP.bat` |
| ffmpeg | `winget install Gyan.FFmpeg` | 영상 프레임 뽑기 |
| Blender 5.x | download.blender.org (zip, 설치 없이 사용) | 풀어서 `C:/Users/SSAFY/tools/blender-5.2.3-windows-x64/` |
| 홀드 검출 모델 | 이 저장소 `weights/holdvol_maskrcnn.pt` | 코드 `scripts/holdvol_maskrcnn.py` |

**명령은 모두 저장소 맨 위 폴더(`지원_ai실험/`)에서** 실행한다. 아래 예시는 공통 변수를 쓴다.
```bash
PY=C:/Users/SSAFY/miniforge3/envs/computer_vision/python.exe
S=scripts/mesh3d
W=out/mesh3d/wall_1102          # 이번 벽의 작업 폴더 (벽마다 새 이름)
```

---

## 1. 현장 촬영 `[사람]`

세 가지를 찍는다. **A는 크기 기준, B·C는 홀드 모양**이다.

### A. 폴리캠 LiDAR — 벽 전체 1번 (5분)
- 아이폰 Pro → Polycam → **Space(LiDAR) 모드**로 찍는다.
- 벽에서 1~2m 떨어져 좌→우 한 번, 폰을 머리 위로 들고 우→좌 한 번 훑는다. 바닥 매트도 조금 담는다.
- 끝나면 **GLTF(GLB)로 내보낸다** → `wall.glb`
- 이유: 사진 3D는 크기(cm)를 모른다. LiDAR는 실제 m 단위라 **크기 기준**으로 쓴다. 홀드 모양은 LiDAR로 안 나온다(메시 간격 약 3cm).

### B. 사진 — 대상 홀드 구역 (20~30분)
| 규칙 | 이유 |
|---|---|
| 홀드에서 **30~60cm** 거리, 홀드 3~5개가 한 장에 들어오게 | 멀리서 찍으면 홀드가 평평하게 복원된다 (10/30 실험에서 확인) |
| **옆으로 걸으면서** 찍기. 제자리에서 폰만 돌리지 않기 | 카메라 위치가 바뀌어야 깊이가 계산된다 |
| 각도 5가지: 정면 / **위에서 45° 내려다보기** / 아래 45° / 좌 45° / 우 45° | 위에서 본 사진이 저그·크림프 걸림면을 담는다 (가장 중요) |
| 옆 사진과 **70% 이상 겹치게** | 겹침이 부족하면 3D가 여러 조각으로 쪼개진다 |
| 1x 렌즈, 플래시 끄기, HDR 끄기, 초점·노출 고정 | 광각 왜곡과 색 변화는 맞추기를 방해한다 |
| 30~50장 | 40장으로 벽 4m 폭이 잘 나왔다 |

### C. 영상 (선택) — 사진으로 못 찍은 옆 구역
- **세로**로 찍고, 천천히 걷는다(초당 30cm 정도). 홀드 가까이에서 위 45° 각도를 꼭 넣는다.
- **원본 화질로 전달한다.** 카카오톡을 거치면 720p로 줄어든다. 드라이브나 카톡 "원본 보내기"를 쓴다.
- **사진 B와 일부 겹치는 구간을 꼭 찍는다.** 영상 3D를 사진 3D에 맞추는 기준이 된다.

### 현장에서 떠나기 전 확인
- 폴리캠 결과를 앱에서 돌려 보고 벽 전체가 들어갔는지 본다.
- 사진에 흐린 장면이 없는지, 위 45° 사진이 있는지 본다.

받은 파일을 한 폴더에 모은다. 예: `1102암장/01. 검정빨강홀드 벽/` (사진 + 영상), `wall.glb`

---

## 2. 사진·영상 정리 (자동)
```bash
$PY $S/prep_images.py --src "1102암장/01. 검정빨강홀드 벽" --photos $W/images --frames $W/vimages
```
- 사진: 회전 정보를 실제로 적용해 `images/`에 저장한다. COLMAP은 폰의 회전 정보를 무시한다.
- 영상: 초당 2장 뽑고, 1초마다 가장 선명한 1장만 남겨 `vimages/`에 저장한다. 흐린 장면과 가로 영상은 뺀다.

## 3. 3D 복원 (자동, 오래 걸림)
```bash
bash $S/run_colmap.sh $W/images  $W/colmap_photo 2000      # 사진
bash $S/run_colmap.sh $W/vimages $W/colmap_video 1280      # 영상 (있으면)
```
- 서버(H200)에서는 해상도를 3200으로 올리고, 할당 GPU 하나에 작업을 여러 개 올린다.
  - 예: `bash $S/run_colmap.sh imgs ws 3200 3,3,3,3,3,3,3,3,3,3,3,3`
  - 작업이 하나면 GPU가 디스크 읽기를 기다리며 논다. 작업 12개로 2.5배 빨라졌다.
- **통과 기준** (화면에 나옴)
  | 항목 | 좋음 | 다시 찍어야 함 |
  |---|---|---|
  | Registered images | 전체의 80% 이상 | 50% 미만 |
  | reprojection error | 1.5px 이하 | 3px 이상 |
  | 모델 개수 | `sparse/0` 하나 | `sparse/1`도 생김 (겹침 부족 구간 있음) |

## 4. cm 맞추기 (자동)
```bash
$PY $S/polycam_scale.py --glb wall.glb --ply $W/colmap_photo/dense/fused.ply \
    --sparse-txt $W/colmap_photo/sparse_txt --out $W/scale.json --check $W/scale_check.png
```
- 결과 `cm_per_unit`: 사진 3D 1단위가 몇 cm인지. 1102 벽은 **45.1**이었다.
- **통과 기준**: inliers 20 이상, 여러 확대 비율의 값이 서로 1% 안쪽(spread가 작음). `scale_check.png`에서 두 정면 사진이 겹쳐 보이면 된다.

## 5. 영상 3D를 사진 3D에 합치기 (영상이 있을 때)
```bash
$PY $S/scale_between.py --a $W/colmap_photo/dense --a-txt $W/colmap_photo/dense_txt \
    --b $W/colmap_video/dense --b-txt $W/colmap_video/dense_txt --pairs 25 --save $W/video_to_photo.npz
$PY $S/merge_clouds.py --a $W/colmap_photo/dense/fused.ply --b $W/colmap_video/dense/fused.ply \
    --T $W/video_to_photo.npz --cm-per-unit 45.1 --out $W/merged.ply
```
- 사진과 영상 프레임에서 같은 지점을 찾아 위치·방향·크기를 한 번에 맞춘다. 1102 벽은 5,214쌍, 중앙 오차 0.13cm였다.
- 출력되는 `scale B->A` × 사진 cm 배율 = **영상 3D의 cm 배율**. 1102 벽은 0.8776 × 45.19 = 39.7이었다. 6단계에서 영상 쪽 홀드를 잴 때 쓴다.
- `merged.ply`는 사진 점을 기본으로 두고, **사진에 없는 곳만 영상 점으로 채운** 합친 벽이다.
- 영상이 사진과 겹치는 구간이 없으면 짝을 못 찾는다(3D 짝 0). 그때는 영상 구역을 따로 4단계로 맞춘다.

## 6. 홀드 분리 + 검수 + cm 측정
**6-1. 자동 분리** (사진 3D, 영상 3D 각각)
```bash
$PY $S/hold_lift.py --dense $W/colmap_photo/dense --sparse-txt $W/colmap_photo/dense_txt \
    --model weights/holdvol_maskrcnn.pt --voxel 0.005 --scales 1,0.5,0.33 --out $W/holds_photo
$PY $S/hold_crops.py --seg $W/holds_photo --npz lift_points.npz --json lift.json \
    --sparse-txt $W/colmap_photo/sparse_txt --images $W/images
```
- 사진마다 홀드 검출 모델로 홀드를 찾고, 여러 사진의 결과를 3D 점에 투표해 홀드 덩어리로 묶는다.
- `--scales 1,0.5,0.33`: 사진을 줄여 가며 다시 검출한다. 가까이 찍어 화면을 꽉 채운 큰 홀드(도넛 등)를 잡기 위해서다.
- `--voxel`은 점 간격(3D 단위)이다. 대략 `0.25 / cm_per_unit`, 즉 0.25cm 간격으로 잡는다.
- 현재는 **빨강(R)과 검정(K)**만 나눈다. 다른 색은 `hold_lift.py`의 `mask_color()`에 조건을 추가한다.

**6-2. 검수** `[사람]`
- `$W/holds_photo/crops.png`를 연다. 번호마다 사진 조각이 있고, **하늘색 테두리**가 그 홀드로 묶인 부분이다.
  - 테두리가 홀드를 감싸면 맞음
  - **가는 선 한 줄**이면 잡음 (카메라 방향으로 늘어진 점)
  - 빨강 테이프, 분홍 홀드가 섞이면 틀림
- 번호 위치는 `lift_overview.png`에서 본다.
- 맞는 번호만 남긴다.
```bash
$PY $S/hold_select.py --seg $W/holds_photo --keep K1,K3,R1,R2 --sparse-txt $W/colmap_photo/sparse_txt
$PY $S/hold_crops.py --seg $W/holds_photo --npz lift_points.npz --json holds_final.json \
    --sparse-txt $W/colmap_photo/sparse_txt --images $W/images --cols 5    # 확정본 그림 다시
```

**6-3. 홀드별 cm**
```bash
$PY $S/hold_shape.py --seg $W/holds_photo --sparse-txt $W/colmap_photo/sparse_txt --cm-per-unit 45.1
```
- 결과는 `$W/holds_photo/shape/`에 생긴다.
  - `shape_summary.json`: 가로·세로·**벽에서 돌출(cm)**
  - `shape_all.png`: 높이맵과 옆모습
  - 홀드별 `.ply`
- 영상 쪽은 같은 명령에 영상 폴더와 영상 cm 배율(5단계 값)을 넣는다.
- 검산: 두 3D에 다 나오는 홀드는 크기·돌출이 1cm 안쪽으로 같아야 한다.

## 7. 표면 메시 — 빈 곳 메움 (자동)
```bash
$PY $S/make_poisson_gif.py --ply $W/merged.ply --sparse-txt $W/colmap_photo/sparse_txt --cm-per-unit 45.1 \
    --trim 0.01 --fill-cm 12 --yaw-offset 12 --save-mesh $W/wall_mesh.ply --out $W/wall_rotate.gif \
    --title "벽 이름"
```
- 점구름으로 진짜 3D 표면(Poisson)을 만든다. 여러 면으로 꺾인 벽도 된다.
- 실제 점에서 12cm 안쪽의 빈 곳은 표면을 남기고, **주변 점 24개의 평균색**으로 칠한다.
- 결과는 `wall_mesh.ply`(이후 단계 입력)와 회전 GIF다.
- `--yaw-offset`: 회전 가운데 각도. 오른쪽 벽을 더 보이려면 +로 준다.

## 8. 시각화 (자동, 필요한 것만)
```bash
# 모노톤 + 격자 + 돌출 등고선, 모든 각도로 회전, 클릭하면 돌출 cm  ← 확인용으로 가장 좋음
$PY $S/make_relief_viewer.py --mesh $W/wall_mesh.ply --sparse-txt $W/colmap_photo/sparse_txt \
    --cm-per-unit 45.1 --title "벽 이름" --template $S/relief_viewer.html --out $W/viewer/wall_relief.html
# 사진 색 + 홀드 번호 + cm 표 (정면 위주)
$PY $S/make_mesh_viewer.py --ply $W/colmap_photo/dense/fused.ply --sparse-txt $W/colmap_photo/sparse_txt \
    --seg $W/holds_photo --cm-per-unit 45.1 --template $S/wall3d_mesh.html --out $W/viewer/wall_photo.html
```
- HTML은 데이터가 안에 들어 있어서 **파일만 열면 된다.** 브라우저 보안 때문에 안 열리면 `python -m http.server`로 폴더를 띄워서 연다.

## 9. Blender용 내보내기 (자동)
```bash
$PY $S/export_wall_cm.py --mesh $W/wall_mesh.ply --sparse-txt $W/colmap_photo/sparse_txt --cm-per-unit 45.1 \
    --tris 300000 --flatten --panels --out $W/blender/wall_cm_panels_300k.ply
$PY $S/export_wall_cm.py --mesh $W/wall_mesh.ply --sparse-txt $W/colmap_photo/sparse_txt --cm-per-unit 45.1 \
    --tris 300000 --out $W/blender/wall_cm_300k.ply                       # 비교용 원본
"C:/Users/SSAFY/tools/blender-5.2.3-windows-x64/blender.exe" --background --python $S/blender_setup.py -- \
    "$(pwd -W)/$W/blender/wall_edit.blend" "$(pwd -W)/$W/blender/wall_cm_panels_300k.ply" "$(pwd -W)/$W/blender/wall_cm_300k.ply"
```
- 좌표를 **cm·벽 기준**으로 바꾼다. x = 벽 앞에서 본 오른쪽, y = 위, z = 벽 밖이다. Blender 화면 숫자가 실제 cm가 된다.
- `--flatten --panels`
  - 벽을 **평평한 판 몇 장**에 붙인다. 오돌토돌한 질감은 없애고, 판이 꺾이는 모서리는 날카롭게 유지한다.
  - 주변보다 1.5cm 넘게 튀어나온 곳은 홀드로 보고 그대로 둔다.
  - 판별 기울기는 `*_panels.json`에 저장된다.
- 삼각형 30만 개면 노트북 Blender에서 편하게 고칠 수 있다(100만 개부터 Edit Mode가 느려짐).
- `wall_edit.blend`는 두 메시가 cm 단위로 미리 불러와진 파일이다. 같은 폴더에 아래 내용의 `Blender로_열기.bat`을 만들어 두면 더블클릭으로 열린다.
  ```bat
  @echo off
  start "" "C:\Users\SSAFY\tools\blender-5.2.3-windows-x64\blender.exe" "%~dp0wall_edit.blend"
  ```

## 10-A. 브라우저 편집기로 다듬기 `[사람]` (Blender가 어려우면 이쪽)
```bash
$PY $S/export_wall_cm.py --mesh $W/wall_mesh.ply --sparse-txt $W/colmap_photo/sparse_txt --cm-per-unit 45.1 \
    --tris 100000 --flatten --panels --split --min-hold-tris 60 --out $W/editor/wall_cm_100k.ply
$PY $S/make_hold_editor.py --ply $W/editor/wall_cm_100k.ply --template $S/hold_editor.html --out $W/editor/hold_editor.html
```
- 삼각형 10만 개로 줄여서, 큰 수정만 빠르게 하는 편집기다. `hold_editor.html`을 브라우저로 연다. 안 열리면 `python -m http.server`로 폴더를 띄운다.
- 화면 조작: 오른쪽 드래그 = 회전, **스페이스+드래그** 또는 휠 드래그 = 이동, 휠 = 확대
- 도구 (숫자키 1~8)
  - 홀드 고르기, 홀드로 칠하기(나누기·넓히기), 벽으로 칠하기, 지우개(면 삭제)
  - 당기기, 밀기, 매끄럽게, 평평하게
- 고른 홀드 처리: **홀드 아님 → 벽으로**, **하나로 합치기**, **통째로 지우기**
- `Ctrl+Z`로 되돌리기
- **PLY로 저장** → `wall_cm_edited.ply`(다운로드 폴더). 면마다 홀드 번호가 들어 있다. 읽기는 아래 명령이다.
  ```bash
  $PY $S/read_edited_ply.py --ply wall_cm_edited.ply --out $W/edited_parts    # 벽·홀드별 PLY + holds_summary.json (홀드별 크기·돌출 cm)
  ```

## 10-B. Blender에서 다듬기 `[사람]` (세밀하게 고칠 때)
**원칙: 벽은 깨끗하게, 홀드는 사진 데이터 그대로.**
다자추 엔진에 필요한 것은 손·발·몸이 닿는 **평평한 벽 판**과 **정확한 홀드**다.

| 순서 | 할 일 | 조작 | 이유 |
|---|---|---|---|
| 1 | 돌려 보며 고칠 곳 메모 | 휠 드래그 회전. 숫자패드 `1` 정면, `3` 옆, `7` 위 | 먼저 다 찾아야 빠르다 |
| 2 | 벽 밖 떠 있는 조각, 부푼 가장자리 지우기 | `Tab` → `3`(면) → 조각에 마우스 두고 `L` → `X` Faces. 넓은 곳은 `B` 박스 선택 | 엔진이 가짜 홀드나 가짜 벽으로 착각한다 |
| 3 | 판 경계 띠 자국, 작은 혹 평평하게 | Sculpt Mode → **Flatten** 브러시 (`F` 크기, `Shift+F` 세기). **모서리와 홀드는 문지르지 않기** | 작은 혹은 홀드 후보가 된다. 판 각도는 벽 접촉 계산에 필요하다 |
| 4 | 벽 구멍 메우기 | `Tab` → `2`(선) → 구멍 테두리 `Alt`+클릭 → `F` (큰 구멍은 Face → Grid Fill) | 구멍이 있으면 손발이 벽을 뚫는 계산이 나온다 |
| 5 | 홀드는 확인만 | 원본 `wall_cm_300k`를 눈 아이콘으로 켜고 끄며 비교. 사라진 얇은 홀드나 붙은 홀드는 **위치만 메모** | 홀드 복원은 원본 데이터로 하는 게 손보다 정확하다 |
| 6 | **하지 말 것** | 벽 전체 `G` 이동, `R` 회전, `S` 크기 변경. Decimate | cm 좌표가 틀어지고, 홀드 디테일이 뭉개진다 |
| 7 | 저장·내보내기 | `Ctrl+S` → 벽 선택 → File → Export → **Stanford (.ply)**, Selection Only → `wall_cm_edited.ply` | 고친 벽만 넘긴다 |

처음 쓰는 사람용 더 자세한 설명은 `out/mesh3d/bkred_1102/blender/Blender_작업순서.md`에 있다.

---

## 넘길 결과물
```
<벽 이름>/
  scale.json                      cm 배율 (사진 3D)
  video_to_photo.npz              영상 → 사진 좌표 변환 (영상이 있을 때)
  wall_mesh.ply                   합친 벽 표면 (빈 곳 메움)
  holds_photo/ holds_video/       holds_final.json · crops_final.png · shape/shape_summary.json (홀드별 cm)
  viewer/wall_relief.html         모노톤 격자 3D 뷰어
  wall_rotate.gif                 회전 GIF
  blender/wall_cm_edited.ply      Blender로 다듬은 최종 벽 (cm, x 오른쪽 · y 위 · z 벽 밖)
  blender/*_panels.json           벽 판별 기울기
```
다음 단계(다자추 엔진용 `wall_frame.json`, `holds_3d.json`, 정사영 + holdmap)는 `wall_cm_edited.ply`와 `holds_*` 폴더로 만든다.

## 자주 막히는 곳
| 증상 | 원인 | 대처 |
|---|---|---|
| 3D에서 홀드가 벽처럼 평평함 | 멀리서, 한 자리에서 찍음 | 30~60cm에서 걸으면서 다시 찍기 |
| `Registered images`가 절반 미만, `sparse/1` 생김 | 겹침 부족, 흐린 사진 | 겹치게 더 찍기. 영상은 `--fps 3`으로 더 촘촘하게 |
| COLMAP 기본 설정에서 "No good initial image pair" | 벽이 평면이고 카메라 이동이 작음 | 다시 찍는 게 최선. 급하면 `mapper`에 `--Mapper.init_min_tri_angle 4` |
| `polycam_scale` inliers가 20 미만 | 정면 사진이 서로 안 닮음 (범위가 다름, 바닥이 잡힘) | `--check` 그림 확인. 사진 3D가 폴리캠 범위 안에 있는지 보기 |
| 큰 홀드(도넛, 큰 슬로퍼)가 안 잡힘 | 홀드가 화면을 꽉 채워 검출 모델이 못 봄 | `--scales 1,0.5,0.33` 사용 (기본값 1만 쓰면 못 잡음) |
| 초크 묻은 검정 홀드가 빠짐 | 밝기가 벽 회색과 비슷 | 이미 "주변 벽보다 어두운가"로 판정함. 그래도 빠지면 `mask_color()`의 0.82 값을 올림 |
| 홀드 후보에 선 모양이 많음 | 카메라 방향으로 늘어진 잡음 점 | 6-2 검수에서 빼기 |
| 도넛·슬로퍼 크기가 실제보다 작음 | 일부 면만 찍힘 | 그 홀드를 둘러싸며 더 찍기 |
| Blender에서 버벅임 | 삼각형이 너무 많음 | 9단계에서 `--tris 150000` |
| 서버 GPU가 0%인데 느림 | 디스크 읽기 대기 | 같은 GPU에 작업 여러 개 (3단계 설명) |

## 스크립트 목록 (`scripts/mesh3d/`)
| 파일 | 단계 | 하는 일 |
|---|---|---|
| `prep_images.py` | 2 | 사진 회전 적용, 영상 프레임 뽑기·선명한 것만 |
| `run_colmap.sh` | 3 | COLMAP 전체 (특징점 → dense → 점 합치기) |
| `polycam_scale.py` | 4 | 폴리캠 LiDAR와 정면 사진을 맞춰 cm 배율 |
| `scale_between.py` | 5 | 두 3D 사이 위치·방향·크기 변환 |
| `merge_clouds.py` | 5 | 두 점구름 합치기 |
| `hold_lift.py` | 6 | 홀드 검출(여러 크기) + 3D 투표 |
| `hold_crops.py` / `hold_select.py` | 6 | 검수 그림 / 확정 홀드만 남기기 |
| `hold_shape.py` | 6 | 홀드별 높이맵·cm |
| `make_poisson_gif.py` | 7 | Poisson 표면 + 빈 곳 평균색 + 회전 GIF |
| `make_relief_viewer.py` + `relief_viewer.html` | 8 | 모노톤 격자 돌출 뷰어 |
| `make_mesh_viewer.py` + `wall3d_mesh.html` | 8 | 사진 색 표면 뷰어 (홀드 번호·cm 표) |
| `make_wall_gif.py` | 8 | 정면 위주 벽의 회전 GIF |
| `export_wall_cm.py` | 9 | cm·벽 좌표, 30만 개, 벽 판 평평하게 |
| `blender_setup.py` | 9 | 메시를 cm 단위로 불러온 `.blend` 만들기 |
| `run_server.sh` / `run_video3.sh` | 3 | H200 서버 실행 예시 |
