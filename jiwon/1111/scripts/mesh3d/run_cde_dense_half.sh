#!/usr/bin/env bash
# c·d벽 dense 를 영상 프레임 절반(1초 간격)만 써서 돌린다. 사진은 전부 쓰고, 카메라 위치는 전체 프레임으로 맞춘 sparse/0 을 그대로 쓴다.
# H200 서버 GPU 3번만 쓴다 (작업 8개).   사용 (서버 ~/hold3d/cde):  bash run_cde_dense_half.sh d c
cd "$(dirname "$0")"
export PATH=~/envs/hold3d/bin:$PATH
G=3; [ -z "$GD" ] && GD=$G,$G,$G,$G,$G,$G,$G,$G
for W in "$@"; do
  WS=$W/colmap
  # 영상 프레임(v_ 폴더)을 이름순(영상별 시간순)으로 하나 걸러 하나 뺀다
  find $W/images -path '*/v_*' -name '*.jpg' | sed "s|^$W/images/||" | sort | awk 'NR % 2 == 0' > $WS/drop.txt
  rm -rf $WS/sparse_half $WS/dense $WS/dense_txt; mkdir -p $WS/sparse_half $WS/dense_txt
  colmap image_deleter --input_path $WS/sparse/0 --output_path $WS/sparse_half --image_names_path $WS/drop.txt >> $WS/log.txt 2>&1
  N=$(colmap model_analyzer --path $WS/sparse_half 2>&1 | grep "Registered images" | grep -o '[0-9]*$')
  echo "== $W: 영상 프레임 $(wc -l < $WS/drop.txt) 장 빼고 $N 장으로 dense $(date +%T)"
  colmap image_undistorter --image_path $W/images --input_path $WS/sparse_half --output_path $WS/dense --max_image_size 3200 >> $WS/log.txt 2>&1
  colmap model_converter --input_path $WS/dense/sparse --output_path $WS/dense_txt --output_type TXT >> $WS/log.txt 2>&1
  echo "== $W: dense 3200px, GPU 작업 $GD $(date +%T)"
  colmap patch_match_stereo --workspace_path $WS/dense --PatchMatchStereo.geom_consistency true --PatchMatchStereo.gpu_index $GD >> $WS/log.txt 2>&1
  echo "== $W: 점 합치기 $(date +%T)"
  colmap stereo_fusion --workspace_path $WS/dense --output_path $WS/dense/fused.ply >> $WS/log.txt 2>&1
  grep "Number of fused" $WS/log.txt | tail -1 | sed 's/.*\] /   /'
done
echo "== 끝 $(date +%T)"
