"""벽 장면 검증: MuJoCo 로드, 홀드별 충돌 조각이 보이는 메시를 얼마나 따라가는지, 렌더.

python -I check_wall.py <장면 폴더>
- fill = 충돌 조각 부피 합 / 보이는 메시 부피 (1 에 가까울수록 모양 그대로, 크면 오목한 곳이 메워짐)
- 렌더: <장면 폴더>/check_front.png (보이는 메시), check_collision.png (충돌 조각만)
"""
import sys, os, json
import numpy as np
import mujoco, trimesh
import PIL.Image as I

D = sys.argv[1]
meta = json.load(open(os.path.join(D, "holds_meta.json"), encoding="utf-8"))["holds"]
m = mujoco.MjModel.from_xml_path(os.path.join(D, "wall_A1102.xml")); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
print(f"geom {m.ngeom}, mesh {m.nmesh}, 충돌 geom {int(((m.geom_contype | m.geom_conaffinity) > 0).sum())}")

rows = []
for h in meta:
    vis = trimesh.load(os.path.join(D, "meshes", h["geom"] + ".stl"))
    hv = sum(trimesh.load(os.path.join(D, "meshes", f'{h["geom"]}_c{j}.stl')).volume for j in range(h["n_hulls"]))
    rows.append((h["id"], h["shape_source"], h["n_hulls"], hv / max(vis.volume, 1e-9), vis.is_watertight))
fill = np.array([r[3] for r in rows])
print(f"fill 중간값 {np.median(fill):.2f}, 90% {np.percentile(fill, 90):.2f}, 최대 {fill.max():.2f} (홀드 {rows[int(fill.argmax())][0]})")
print("닫히지 않은 보이는 메시:", [r[0] for r in rows if not r[4]])
for s in sorted({r[1] for r in rows}):
    f = [r[3] for r in rows if r[1] == s]; n = [r[2] for r in rows if r[1] == s]
    print(f"  {s[:22]:22s} 홀드 {len(f):3d}, 조각 평균 {np.mean(n):.1f}, fill 중간값 {np.median(f):.2f}")

r = mujoco.Renderer(m, 960, 1280)
cam = mujoco.MjvCamera(); cam.lookat[:] = [-0.8, 0.2, 2.0]; cam.distance = 7.5; cam.azimuth = 90; cam.elevation = -5
opt = mujoco.MjvOption()
r.update_scene(d, cam, opt); I.fromarray(r.render()).save(os.path.join(D, "check_front.png"))
opt.geomgroup[:] = 0; opt.geomgroup[0] = 1; opt.geomgroup[3] = 1     # 벽 판·바닥(0) + 충돌 조각(3)
r.update_scene(d, cam, opt); I.fromarray(r.render()).save(os.path.join(D, "check_collision.png"))
print("saved renders")
