"""VGGT로 여러 장 사진에서 카메라·깊이·점구름을 한 번에 추정한다.

첫 번째 사진(--ref)이 월드 좌표계 기준(extrinsic = 단위행렬)이 된다.
결과: <out>/vggt.npz (points, conf, colors, extrinsic, intrinsic, names, size) + vggt.ply
"""
import argparse, glob, os
import numpy as np
import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--ref", required=True, help="기준 사진 파일명 (월드 좌표계)")
ap.add_argument("--weights", default="C:/Users/SSAFY/tools/weights/vggt_1b.pt")
ap.add_argument("--out", required=True)
ap.add_argument("--max", type=int, default=11, help="GPU 메모리 때문에 장수 제한")
ap.add_argument("--skip-burst", action="store_true", help="'(0)' 같은 연사 중복 사진 제외")
a = ap.parse_args()

names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.images, "*.jpg")))
if a.skip_burst:
    names = [n for n in names if "(" not in n]
names.remove(a.ref)
step = max(1, len(names) / (a.max - 1))
names = [a.ref] + [names[int(i * step)] for i in range(min(a.max - 1, len(names)))]
print("images:", names)

dev = "cuda"
dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
model = VGGT()
model.load_state_dict(torch.load(a.weights, map_location="cpu"))
model = model.to(dev).eval()

imgs = load_and_preprocess_images([os.path.join(a.images, n) for n in names]).to(dev)
with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
    pred = model(imgs[None])
ext, intr = pose_encoding_to_extri_intri(pred["pose_enc"], imgs.shape[-2:])
depth = pred["depth"][0].float().cpu().numpy()
conf = pred["depth_conf"][0].float().cpu().numpy()
ext, intr = ext[0].float().cpu().numpy(), intr[0].float().cpu().numpy()
pts = unproject_depth_map_to_point_map(depth, ext, intr)  # (S,H,W,3)
cols = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
print("peak GPU MB", torch.cuda.max_memory_allocated() // 2**20)

os.makedirs(a.out, exist_ok=True)
np.savez_compressed(os.path.join(a.out, "vggt.npz"), points=pts.astype(np.float32), conf=conf,
                    colors=cols, extrinsic=ext, intrinsic=intr, names=np.array(names),
                    size=np.array(imgs.shape[-2:]))
P, C, Q = pts.reshape(-1, 3), cols.reshape(-1, 3), conf.reshape(-1)
keep = Q > np.percentile(Q, 40)
with open(os.path.join(a.out, "vggt.ply"), "w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {keep.sum()}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for p, c in zip(P[keep], C[keep]):
        f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]}\n")
print("saved", keep.sum(), "points")
