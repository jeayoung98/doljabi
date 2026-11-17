"""02.b벽: 영상 모델 3개(메인 v03~07, v00, v02)의 홀드 후보를 LiDAR 3 좌표(m)로 모아 정면 그림 한 장에 번호로 찍는다 (검수용).
번호 앞글자: V=메인 영상, A=v00 영상, B=v02 영상. 출력: review_overview.jpg, candidates_lidar.json
"""
import json, numpy as np, cv2, trimesh
from PIL import Image, ImageDraw, ImageFont
G = "1102암장/02.b벽 (민트-주황색 홀드 문제)/"; W = "out/mesh3d/b_mintorange_1102/"
s = trimesh.load(G + "Copy of 3.glb"); g = list(s.geometry.values())[0].copy(); g.apply_transform(s.graph.get(s.graph.nodes_geometry[0])[0])
Pp, fi = trimesh.sample.sample_surface(g, 6_000_000, seed=0)
tex = np.asarray(g.visual.material.baseColorTexture)[..., :3]
bary = trimesh.triangles.points_to_barycentric(g.triangles[fi], Pp); uv = (g.visual.uv[g.faces[fi]] * bary[:, :, None]).sum(1)
H, Wd = tex.shape[:2]; Cp = tex[np.clip(((1 - uv[:, 1]) * H).astype(int), 0, H - 1), np.clip((uv[:, 0] * Wd).astype(int), 0, Wd - 1)]
fn = g.face_normals; ar = g.area_faces; k = np.abs(fn[:, 1]) < 0.8
v = (fn[k] * ar[k, None]).sum(0); v[1] = 0; v /= np.linalg.norm(v); up = np.array([0, 1., 0]); rt = np.cross(up, v)
keep = Pp[:, 1] > Pp[:, 1].min() + 0.05; P, C = Pp[keep], Cp[keep]
u0, w0 = (P @ rt).min(), (P @ up).max(); res = 0.004
def pix(X): return (X @ rt - u0) / res, (w0 - X @ up) / res
i, j = [a.astype(int) for a in pix(P)]; d = P @ v
img = np.full((j.max() + 1, i.max() + 1, 3), 255, np.uint8); o = np.argsort(d); img[j[o], i[o]] = C[o]; img = cv2.medianBlur(img, 3)
img = (img * 0.55 + 255 * 0.45).astype(np.uint8)    # 바탕은 흐리게

Tm = np.array(json.load(open(W + "lidar_fit_video.json"))["T_colmap_to_lidar3_m"])
sub = json.load(open(W + "lidar_fit_subvideos.json"))
models = [("V", "holds_video", Tm), ("A", "holds_v00", np.array(sub["v00"]["T_colmap_to_lidar3_m"])), ("B", "holds_v02", np.array(sub["v02"]["T_colmap_to_lidar3_m"]))]
FACE = {"orange": (255, 140, 26), "mint": (60, 191, 168)}
cands = []
for pre, folder, T in models:
    D = np.load(W + folder + "/lift_points.npz"); Pm = D["P"]
    for h in json.load(open(W + folder + "/lift.json", encoding="utf-8")):
        X = Pm[D["idx_" + h["id"]]] @ T[:3, :3].T + T[:3, 3]
        cands.append(dict(id=pre + "-" + h["id"], model=folder, src_id=h["id"], color=h["color"], n=h["n"], center_m=X.mean(0).tolist(),
                          size_cm=float(np.ptp(X, 0).max() * 100), X=X))
im = Image.fromarray(img); dr = ImageDraw.Draw(im)
font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 30)
for c in cands:
    X = c["X"][::max(1, len(c["X"]) // 4000)]; pu, pv = pix(X)
    for a_, b_ in zip(pu.astype(int), pv.astype(int)): dr.point((a_, b_), fill=FACE[c["color"]])
for c in cands:
    cu, cv = pix(np.array(c["center_m"])); t = c["id"]; bb = dr.textbbox((cu, cv), t, font=font, anchor="mm")
    dr.rounded_rectangle((bb[0] - 6, bb[1] - 4, bb[2] + 6, bb[3] + 4), 8, fill=FACE[c["color"]], outline=(0, 0, 0), width=2)
    dr.text((cu, cv), t, font=font, fill="white", anchor="mm")
im.save(W + "review_overview.jpg", quality=88)
# 서로 가까운 후보 (같은 홀드를 두 모델이 잡았을 수 있음)
for a_ in range(len(cands)):
    for b_ in range(a_ + 1, len(cands)):
        dd = np.linalg.norm(np.array(cands[a_]["center_m"]) - np.array(cands[b_]["center_m"])) * 100
        if dd < 15: print(f"가까움: {cands[a_]['id']} ↔ {cands[b_]['id']} {dd:.1f}cm")
for c in cands: c.pop("X")
json.dump(cands, open(W + "candidates_lidar.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for c in cands: print(c["id"], c["color"], "크기 %.0fcm" % c["size_cm"])
