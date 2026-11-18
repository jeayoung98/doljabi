#!/usr/bin/env bash
# 02.b벽: 노트북에서 맞춘 COLMAP 모델 2개의 dense 를 H200 서버 GPU 3번 하나만 써서 돌린다 (다른 GPU 는 안 건드림).
#   wall  = 벽 전체 모델 (갤럭시 사진 30 + 갤럭시 영상 + iPhone 4K 프레임), dense 3200px
#   close = 홀드 근접 영상 모델 (iPhone 1080p IMG_709x), dense 1920px (원본 크기)
#   사용: cd ~/hold3d/b_all && unzip -oq b_all_upload.zip && nohup bash run_b_all_server.sh > run.log 2>&1 &
# GPU 3 에 patch_match 작업 4개를 같이 올려 사용률을 채운다.
# 결과: results_b_all.zip (모델별 dense_txt, fused.ply) — 깊이맵은 서버에 남겨 둔다 (홀드 검출용)
set -e
cd "$(dirname "$0")"
export PATH=~/envs/hold3d/bin:$PATH
G=3; IMG=all_images
run () {   # $1 이름, $2 dense 최대 해상도
  local WS=colmap_$1
  mkdir -p $WS/dense_txt
  echo "== $1: 왜곡 보정 $(date +%T)"
  colmap image_undistorter --image_path $IMG --input_path $WS/sparse --output_path $WS/dense --max_image_size $2 > $WS/log.txt 2>&1
  colmap model_converter --input_path $WS/dense/sparse --output_path $WS/dense_txt --output_type TXT >> $WS/log.txt 2>&1
  echo "== $1: dense ${2}px, GPU $G 작업 4개 $(date +%T)"
  colmap patch_match_stereo --workspace_path $WS/dense --PatchMatchStereo.geom_consistency true \
    --PatchMatchStereo.gpu_index $G,$G,$G,$G >> $WS/log.txt 2>&1
  echo "== $1: 점 합치기 $(date +%T)"
  colmap stereo_fusion --workspace_path $WS/dense --output_path $WS/dense/fused.ply >> $WS/log.txt 2>&1
  grep "Number of fused" $WS/log.txt | sed 's/.*\] /   /'
}
run wall 3200
run close 1920
rm -f results_b_all.zip; zip -qr results_b_all.zip colmap_wall/dense_txt colmap_wall/dense/fused.ply colmap_close/dense_txt colmap_close/dense/fused.ply
ls -la results_b_all.zip; echo "== 끝 $(date +%T)"
