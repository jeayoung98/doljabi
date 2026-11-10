"""1026 홀드 crop(out/server_1026/hold_1026_crops.npz) 마다 Depth Anything V2 Small 상대 깊이 -> hold_1026_depth.npz (float16, crop 마다 평균0·표준편차1).
  holdcls_depth.depth_maps 와 같은 방식(이전 깊이 실험과 동일).
"""
import os, sys, numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from holdcls_depth import depth_maps

B = "out/server_1026"
z = np.load(os.path.join(B, "hold_1026_crops.npz")); data, off = z["data"], z["offsets"]
X = np.stack([cv2.imdecode(data[off[i]:off[i + 1]], cv2.IMREAD_COLOR) for i in range(len(off) - 1)])
D = depth_maps(X, "cuda", bs=16)
np.savez_compressed(os.path.join(B, "hold_1026_depth.npz"), d=D); print(D.shape, D.dtype)
