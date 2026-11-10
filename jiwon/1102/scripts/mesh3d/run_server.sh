#!/usr/bin/env bash
# H200 서버(JupyterHub 터미널)에서 홀드 3D 복원을 한 번에 돌린다. 공용 환경은 건드리지 않고 ~/envs/hold3d 만 쓴다.
#   준비: conda create -y -p ~/envs/hold3d -c conda-forge --override-channels python=3.11 "colmap=4.2.1=*cuda*"
#   사용: cd ~/hold3d && unzip -oq server_upload.zip && nohup bash run_server.sh > run.log 2>&1 &
# 결과: results/ (COLMAP sparse TXT·fused.ply·depth 없는 요약, VGGT npz, 홀드 분리 결과) → results.zip
set -e
cd "$(dirname "$0")"
ENV=~/envs/hold3d
export PATH=$ENV/bin:$PATH
PY=$ENV/bin/python
# 가장 한가한 GPU 하나만 쓴다 (공용 서버)
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
echo "GPU $CUDA_VISIBLE_DEVICES"; colmap -h | head -2
mkdir -p results

echo "== 파이썬 패키지"
$PY -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
$PY -m pip install -q "numpy<2.3" open3d trimesh einops safetensors huggingface_hub opencv-python-headless matplotlib scipy pillow
[ -d vggt ] || git clone -q --depth 1 https://github.com/facebookresearch/vggt.git
$PY -m pip install -q --no-deps -e vggt
[ -f vggt_1b.pt ] || wget -q -O vggt_1b.pt https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt
mkdir -p ~/.fonts && [ -f ~/.fonts/NanumGothic.ttf ] || wget -q -O ~/.fonts/NanumGothic.ttf https://github.com/google/fonts/raw/main/ofl/nanumgothic/NanumGothic-Regular.ttf || true

run_colmap () {   # $1 이미지 폴더, $2 작업 폴더, $3 dense 최대 해상도
  local IMG=$1 WS=$2 RES=$3
  mkdir -p "$WS/sparse" "$WS/sparse_txt" "$WS/dense_txt"
  colmap feature_extractor --image_path "$IMG" --database_path "$WS/database.db" \
    --ImageReader.single_camera 1 --ImageReader.camera_model OPENCV --SiftExtraction.max_num_features 16000
  colmap exhaustive_matcher --database_path "$WS/database.db"
  colmap mapper --image_path "$IMG" --database_path "$WS/database.db" --output_path "$WS/sparse"
  colmap model_analyzer --path "$WS/sparse/0"
  colmap model_converter --input_path "$WS/sparse/0" --output_path "$WS/sparse_txt" --output_type TXT
  colmap image_undistorter --image_path "$IMG" --input_path "$WS/sparse/0" --output_path "$WS/dense" --max_image_size "$RES"
  colmap model_converter --input_path "$WS/dense/sparse" --output_path "$WS/dense_txt" --output_type TXT
  colmap patch_match_stereo --workspace_path "$WS/dense" --PatchMatchStereo.geom_consistency true
  colmap stereo_fusion --workspace_path "$WS/dense" --output_path "$WS/dense/fused.ply"
  mkdir -p "results/$WS"; cp -r "$WS/sparse_txt" "$WS/dense_txt" "$WS/dense/fused.ply" "results/$WS/"
  ls "$WS"/sparse
}

echo "== 1) 사진 40장 COLMAP (dense 3200px)"
time run_colmap images colmap_photo 3200
echo "== 2) 홀드 검출 모델 + 3D 투표로 홀드 나누기"
time $PY scripts/hold_lift.py --dense colmap_photo/dense --sparse-txt colmap_photo/dense_txt --model weights/holdvol_maskrcnn.pt --voxel 0.005 --out results/lift_photo
echo "== 3) VGGT 사진 40장 한 번에"
time $PY scripts/vggt_run.py --images images --ref img_00.jpg --out results/vggt_photo --max 40 --weights vggt_1b.pt
echo "== 4) 영상 프레임 COLMAP"
time run_colmap vimages colmap_video 1280 || echo "!! 영상 복원 실패"

cd results && zip -qr ../results.zip . && cd .. && ls -la results.zip
echo "== 끝"
