#!/usr/bin/env bash
# run_server.sh 를 멈춘 뒤 이어서: COLMAP 깊이 계산을 '쉬고 있는 GPU 여러 장'에 나눠 돌린다 (이미 만든 깊이맵은 COLMAP 이 건너뜀).
set -e
cd ~/hold3d
ENV=~/envs/hold3d; export PATH=$ENV/bin:$PATH; PY=$ENV/bin/python
# 사용률 15% 미만 + 남은 메모리 20GB 이상인 GPU 최대 4장
G=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '$2<15 && ($4-$3)>20000 {print $1}' | head -4 | paste -sd,)
echo "GPUs $G"
G1=${G%%,*}

dense_multi () {   # $1 작업 폴더
  colmap patch_match_stereo --workspace_path "$1/dense" --PatchMatchStereo.geom_consistency true --PatchMatchStereo.gpu_index "$G"
  colmap stereo_fusion --workspace_path "$1/dense" --output_path "$1/dense/fused.ply"
  mkdir -p "results/$1"; cp -r "$1/sparse_txt" "$1/dense_txt" "$1/dense/fused.ply" "results/$1/"
}

echo "== 1) 사진 40장 dense 이어서 (GPU $G)"
time dense_multi colmap_photo
echo "== 2) 홀드 검출 모델 + 3D 투표로 홀드 나누기"
time CUDA_VISIBLE_DEVICES=$G1 $PY scripts/hold_lift.py --dense colmap_photo/dense --sparse-txt colmap_photo/dense_txt --model weights/holdvol_maskrcnn.pt --voxel 0.005 --out results/lift_photo
echo "== 3) VGGT 사진 40장 한 번에"
time CUDA_VISIBLE_DEVICES=$G1 $PY scripts/vggt_run.py --images images --ref img_00.jpg --out results/vggt_photo --max 40 --weights vggt_1b.pt
echo "== 4) 영상 프레임 COLMAP"
W=colmap_video; mkdir -p $W/sparse $W/sparse_txt $W/dense_txt
time ( colmap feature_extractor --image_path vimages --database_path $W/database.db --ImageReader.single_camera 1 --ImageReader.camera_model OPENCV --FeatureExtraction.gpu_index $G1 &&
  colmap exhaustive_matcher --database_path $W/database.db --FeatureMatching.gpu_index $G1 &&
  colmap mapper --image_path vimages --database_path $W/database.db --output_path $W/sparse &&
  colmap model_analyzer --path $W/sparse/0 &&
  colmap model_converter --input_path $W/sparse/0 --output_path $W/sparse_txt --output_type TXT &&
  colmap image_undistorter --image_path vimages --input_path $W/sparse/0 --output_path $W/dense --max_image_size 1280 &&
  colmap model_converter --input_path $W/dense/sparse --output_path $W/dense_txt --output_type TXT &&
  dense_multi $W ) || echo "!! 영상 복원 실패"

cd results && zip -qr ../results.zip . && cd .. && ls -la results.zip
echo "== 끝"
