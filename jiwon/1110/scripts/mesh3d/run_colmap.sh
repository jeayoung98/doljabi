#!/usr/bin/env bash
# COLMAP 한 번에: 특징점 → 매칭 → 카메라 맞추기 → dense 깊이 → 점 합치기.
#   사용: bash run_colmap.sh <이미지 폴더> <작업 폴더> [dense 최대 해상도=2000] [GPU 목록=0]
#   예:   bash run_colmap.sh out/x/images out/x/colmap 2000
#         서버 GPU 3번에 작업 12개:  bash run_colmap.sh imgs ws 3200 3,3,3,3,3,3,3,3,3,3,3,3
# COLMAP 실행 파일은 환경변수 COLMAP 으로 바꿀 수 있다 (기본: 노트북 경로, 없으면 PATH 의 colmap).
set -e
IMG=$1; WS=$2; RES=${3:-2000}; GPU=${4:-0}
C=${COLMAP:-C:/Users/SSAFY/tools/colmap/COLMAP.bat}; command -v "$C" >/dev/null 2>&1 || [ -f "$C" ] || C=colmap
G1=${GPU%%,*}
# CAM_PER_FOLDER=1 이면 하위 폴더마다 카메라 하나 (기기가 여러 대일 때). 기본은 전체 카메라 하나.
[ "${CAM_PER_FOLDER:-0}" = 1 ] && CAMOPT="--ImageReader.single_camera_per_folder 1" || CAMOPT="--ImageReader.single_camera 1"
mkdir -p "$WS/sparse" "$WS/sparse_txt" "$WS/dense_txt"
echo "== 1/5 특징점";      "$C" feature_extractor --image_path "$IMG" --database_path "$WS/database.db" \
                             $CAMOPT --ImageReader.camera_model OPENCV \
                             --SiftExtraction.max_num_features 16000 --FeatureExtraction.gpu_index "$G1" > "$WS/log.txt" 2>&1
echo "== 2/5 매칭";        "$C" exhaustive_matcher --database_path "$WS/database.db" --FeatureMatching.gpu_index "$G1" >> "$WS/log.txt" 2>&1
echo "== 3/5 카메라 맞추기"; "$C" mapper --image_path "$IMG" --database_path "$WS/database.db" --output_path "$WS/sparse" >> "$WS/log.txt" 2>&1
# 모델이 여러 개면 사진이 가장 많이 들어간 것을 sparse/0 으로 바꿔 둔다 (mapper 가 늘 0 번을 제일 크게 만들지는 않음)
BEST=0; BN=0
for d in "$WS"/sparse/*/; do d=${d%/}; n=$("$C" model_analyzer --path "$d" 2>&1 | grep "Registered images" | grep -o '[0-9]*$')
  [ "${n:-0}" -gt "$BN" ] && BN=$n && BEST=$(basename "$d"); done
[ "$BEST" != 0 ] && mv "$WS/sparse/0" "$WS/sparse/_tmp" && mv "$WS/sparse/$BEST" "$WS/sparse/0" && mv "$WS/sparse/_tmp" "$WS/sparse/$BEST" \
  && echo "   가장 큰 모델 sparse/$BEST ($BN장) → sparse/0 으로 바꿈"
"$C" model_analyzer --path "$WS/sparse/0" 2>&1 | grep -E "Registered images|reprojection" | sed 's/.*\] /   /'
ls "$WS/sparse" | grep -qv '^0$' && echo "   !! 모델이 여러 개로 쪼개짐 (sparse/1 ...) → 사진끼리 겹침이 부족한 구간이 있음"
"$C" model_converter --input_path "$WS/sparse/0" --output_path "$WS/sparse_txt" --output_type TXT >> "$WS/log.txt" 2>&1
echo "== 4/5 dense 깊이 (오래 걸림)"
"$C" image_undistorter --image_path "$IMG" --input_path "$WS/sparse/0" --output_path "$WS/dense" --max_image_size "$RES" >> "$WS/log.txt" 2>&1
"$C" model_converter --input_path "$WS/dense/sparse" --output_path "$WS/dense_txt" --output_type TXT >> "$WS/log.txt" 2>&1
"$C" patch_match_stereo --workspace_path "$WS/dense" --PatchMatchStereo.geom_consistency true --PatchMatchStereo.gpu_index "$GPU" >> "$WS/log.txt" 2>&1
echo "== 5/5 점 합치기"
"$C" stereo_fusion --workspace_path "$WS/dense" --output_path "$WS/dense/fused.ply" >> "$WS/log.txt" 2>&1
grep "Number of fused" "$WS/log.txt" | sed 's/.*\] /   /'
echo "== 끝: $WS/dense/fused.ply"
