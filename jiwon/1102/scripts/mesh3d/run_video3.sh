#!/usr/bin/env bash
# 영상 프레임 dense 를 우리 할당 GPU(3번) 하나에서만 이어 돌린다. 작업 4개를 같은 GPU 에 올려 사용률을 채운다.
cd ~/hold3d
export PATH=~/envs/hold3d/bin:$PATH
W=colmap_video
echo "== 4b) 영상 dense (GPU 3 x4)"
time colmap patch_match_stereo --workspace_path $W/dense --PatchMatchStereo.geom_consistency true --PatchMatchStereo.gpu_index 3,3,3,3
colmap stereo_fusion --workspace_path $W/dense --output_path $W/dense/fused.ply
mkdir -p results/$W; cp -r $W/sparse_txt $W/dense_txt $W/dense/fused.ply results/$W/
cd results && zip -qr ../results.zip . && cd ..
echo "== 끝"
