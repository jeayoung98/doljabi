#!/usr/bin/env bash
# c·d·e벽 COLMAP 을 H200 서버 GPU 3번 하나만 써서 돌린다 (다른 GPU 는 안 건드림). 원본은 cde_fetch.sh 가 드라이브에서 서버로 바로 받아 둔다.
#   사용 (서버 ~/hold3d/cde):  nohup bash run_cde_server.sh sparse c d e > sparse.log 2>&1 &     카메라 맞추기까지
#                              nohup bash run_cde_server.sh dense c d e > dense.log 2>&1 &       dense 3200px + 점 합치기
cd "$(dirname "$0")"
export PATH=~/envs/hold3d/bin:$PATH
G=3; MODE=$1; shift; [ -z "$GD" ] && GD=$G,$G,$G,$G      # GD = dense 작업 목록 (같은 GPU 번호를 여러 번 쓰면 그 GPU 에 작업 여러 개)

sparse () {
  local W=$1 WS=$1/colmap
  rm -rf $WS; mkdir -p $WS/sparse $WS/sparse_txt
  echo "== $W: 특징점 $(date +%T)"
  colmap feature_extractor --image_path $W/images --database_path $WS/database.db --ImageReader.single_camera_per_folder 1 \
    --ImageReader.camera_model OPENCV --SiftExtraction.max_num_features 16000 --FeatureExtraction.gpu_index $G > $WS/log.txt 2>&1
  echo "== $W: 매칭 $(date +%T)"
  colmap exhaustive_matcher --database_path $WS/database.db --FeatureMatching.gpu_index $G >> $WS/log.txt 2>&1
  echo "== $W: 카메라 맞추기 $(date +%T)"
  colmap mapper --image_path $W/images --database_path $WS/database.db --output_path $WS/sparse >> $WS/log.txt 2>&1
  local BEST=0 BN=0 d n
  for d in $WS/sparse/*/; do d=$(basename $d); n=$(colmap model_analyzer --path $WS/sparse/$d 2>&1 | grep "Registered images" | grep -o '[0-9]*$')
    echo "   모델 $d: $n 장"; [ "$n" -gt "$BN" ] && BN=$n && BEST=$d; done
  if [ "$BEST" != 0 ]; then mv $WS/sparse/0 $WS/sparse/_tmp; mv $WS/sparse/$BEST $WS/sparse/0; mv $WS/sparse/_tmp $WS/sparse/$BEST; echo "   가장 큰 모델 $BEST → sparse/0"; fi
  colmap model_analyzer --path $WS/sparse/0 2>&1 | grep -E "Registered images|Points|reprojection" | sed 's/.*\] /   /'
  echo "   입력 $(find $W/images -name '*.jpg' | wc -l) 장"
  colmap model_converter --input_path $WS/sparse/0 --output_path $WS/sparse_txt --output_type TXT >> $WS/log.txt 2>&1
}

dense () {
  local W=$1 WS=$1/colmap
  rm -rf $WS/dense $WS/dense_txt; mkdir -p $WS/dense_txt
  echo "== $W: 왜곡 보정 $(date +%T)"
  colmap image_undistorter --image_path $W/images --input_path $WS/sparse/0 --output_path $WS/dense --max_image_size 3200 >> $WS/log.txt 2>&1
  colmap model_converter --input_path $WS/dense/sparse --output_path $WS/dense_txt --output_type TXT >> $WS/log.txt 2>&1
  echo "== $W: dense 3200px, GPU 작업 $GD $(date +%T)"
  colmap patch_match_stereo --workspace_path $WS/dense --PatchMatchStereo.geom_consistency true --PatchMatchStereo.gpu_index $GD >> $WS/log.txt 2>&1
  echo "== $W: 점 합치기 $(date +%T)"
  colmap stereo_fusion --workspace_path $WS/dense --output_path $WS/dense/fused.ply >> $WS/log.txt 2>&1
  grep "Number of fused" $WS/log.txt | sed 's/.*\] /   /'
}

if [ "$MODE" = sparse ]; then      # 벽들을 같이 돌린다 (전부 GPU 3번, 벽마다 로그 sparse_<벽>.log)
  for W in "$@"; do (sparse $W > sparse_$W.log 2>&1 || echo "!! $W sparse 실패" >> sparse_$W.log) & done; wait
  for W in "$@"; do cat sparse_$W.log; done
else for W in "$@"; do $MODE $W || echo "!! $W $MODE 실패"; done; fi
echo "== 끝 $(date +%T)"
