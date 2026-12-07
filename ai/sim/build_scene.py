"""A벽(1102) MuJoCo 벽 장면: 벽 = wall_frame 패널 평판, 바닥, 홀드 = holds_3d id 별 (보이는 메시 + 충돌용 볼록 조각).

python -I build_scene.py <aligned> <wallmesh_1102> <hold_sources.json> <출력 폴더> [panel_outline.json]
좌표: wall_frame (m, x 오른쪽, y 위, z 벽 밖) → MuJoCo (x, -z, y - floor_y). 바닥이 z=0, 벽 밖이 -y.

홀드 형상: hold_sources.json (hold_sources.py) 에서 윤곽을 60% 이상 덮는 소스 중 해상도가 가장 좋은 것
(홀드 스캔 1.5·3.7mm > 비디오 메시 13mm > Polycam 25mm). 그 표면을 윤곽으로 잘라 벽 판까지 내려 막은
닫힌 메시를 만들고, CoACD 로 볼록 조각 여러 개로 쪼갠다 (저그 안쪽 같은 오목함 유지).
덮는 소스가 없으면 윤곽 + 돌출 높이로 만든 뿔대 (synthetic).
"""
import sys, os, json
from multiprocessing import Pool
import numpy as np
import trimesh
from matplotlib.path import Path

A = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)          # frame → sim 회전
COLOUR = {"red": ".85 .15 .12", "yellow": ".95 .8 .15", "blue": ".15 .35 .85", "green": ".2 .7 .3", "black": ".12 .12 .12",
          "white": ".92 .92 .9", "grey": ".6 .6 .6", "cyan": ".2 .8 .85", "pink": ".95 .45 .7", "purple": ".55 .3 .75"}
f3 = lambda v: " ".join(f"{x:.5f}" for x in v)

def quat(R):  # 회전행렬 → MuJoCo quat (w x y z)
    w = np.sqrt(max(0, 1 + np.trace(R))) / 2
    if w > 1e-6:
        return [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2; q = [0, 0, 0, 0]
    q[0] = (R[k, j] - R[j, k]) / s; q[i + 1] = s / 4; q[j + 1] = (R[j, i] + R[i, j]) / s; q[k + 1] = (R[k, i] + R[i, k]) / s
    return q

def crop(M, h, p):
    """윤곽 안·판 위 표면 조각 (꼭짓점 셋 다 윤곽 안인 면)."""
    c = np.array(h["centroid"])
    near = np.linalg.norm(M.vertices - c, axis=1) < max(h["size_cm"]) / 100 + 0.1
    fi = np.where(near[M.faces].all(1))[0]
    if not len(fi): return None
    sub = M.submesh([fi], append=True)
    d = sub.vertices - p["origin"]; u, v, w = d @ p["x"], d @ p["y"], d @ p["normal"]
    top = max(h["relief_max_cm"], 1) / 100 + 0.03
    ok = Path(np.array(h["outline_panel_m"])).contains_points(np.stack([u, v], 1)) & (w > -0.01) & (w < top)
    fi = np.where(ok[sub.faces].all(1))[0]
    return sub.submesh([fi], append=True) if len(fi) else None

def close_down(patch, p):
    """표면 조각을 판 평면 1cm 아래까지 내려 옆면·밑면을 막은 닫힌 메시."""
    V, F = patch.vertices, patch.faces
    w = (V - p["origin"]) @ p["normal"]
    B = V - np.outer(w + 0.01, p["normal"])
    n = len(V); faces = [F, F[:, ::-1] + n]
    e = np.sort(patch.edges, 1); u, cnt = np.unique(e, axis=0, return_counts=True)
    edge_set = {tuple(x) for x in u[cnt == 1]}
    for a, b in patch.edges:                 # 경계 변 (면 방향 그대로) → 옆면 사각형
        if (min(a, b), max(a, b)) in edge_set:
            faces.append(np.array([[b, a, a + n], [b, a + n, b + n]]))
    m = trimesh.Trimesh(np.vstack([V, B]), np.vstack(faces), process=True)
    m.fix_normals()
    return m

def frustum(h, p):
    poly = np.array(h["outline_panel_m"])
    base = p["origin"] + np.outer(poly[:, 0], p["x"]) + np.outer(poly[:, 1], p["y"]) - p["normal"] * 0.01
    c = base.mean(0)
    return trimesh.convex.convex_hull(np.vstack([base, c + (base - c) * 0.6 + p["normal"] * (max(h["relief_max_cm"], 1) / 100 + 0.01)]))

def decompose(args):
    V, F, cache = args                       # cache: 같은 입력이면 다시 안 돌림 (홀드 하나에 수십 초)
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); return list(z["parts"])
    import coacd
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(V, F), threshold=0.05, max_convex_hull=8, preprocess_mode="auto")
    parts = [(np.asarray(v), np.asarray(f)) for v, f in parts]
    np.savez(cache, parts=np.array(parts, dtype=object))
    return parts

def main():
    AL, WM, SRCJ, OUT = sys.argv[1:5]
    PANJ = sys.argv[5] if len(sys.argv) > 5 else None             # panel_outline.py 결과 (없으면 extent 직사각형)
    os.makedirs(os.path.join(OUT, "meshes"), exist_ok=True)
    wf = json.load(open(os.path.join(AL, "wall_frame.json"), encoding="utf-8"))
    holds = json.load(open(os.path.join(AL, "holds_3d.json"), encoding="utf-8"))["holds"]
    choice = {r["id"]: r for r in json.load(open(SRCJ, encoding="utf-8"))}
    pan = {p["id"]: {k: np.array(v) if isinstance(v, list) else v for k, v in p.items()} for p in wf["panels"]}
    FY = wf["floor_y"]
    to_sim = lambda P: (np.asarray(P) @ A.T) + np.array([0, 0, -FY])
    T = np.array(json.load(open(os.path.join(WM, "registration", "transform.json"), encoding="utf-8"))["M_mesh_cm_to_frame_m"])

    src = {}
    def load(s):
        if s not in src:
            if s == "video_5":
                src[s] = trimesh.load(os.path.join(WM, "5_cm_30만.ply"), process=False); src[s].apply_transform(T)
            else:
                src[s] = trimesh.load(os.path.join(AL, s), force="mesh")
        return src[s]

    # 1) 홀드마다 소스 고르고 닫힌 메시 만들기
    solids, meta = [], []
    for h in holds:
        r, p = choice[h["id"]], pan[h["panel"]]
        cand = [(k, r[k]) for k in ("own", "video_5") if r[k]["cover"] >= 0.6]
        key = min(cand, key=lambda x: x[1]["res_mm"])[0] if cand else None
        s = (h["source"] if key == "own" else "video_5") if key else None
        patch = crop(load(s), h, p) if s else None
        solid = close_down(patch, p) if patch is not None and len(patch.faces) >= 8 else None
        if solid is None: s = None; solid = frustum(h, p)
        solids.append(solid)
        meta.append({"id": h["id"], "geom": f"h{h['id']:03d}", "panel": h["panel"], "class": h["class"], "colour": h["colour"],
                     "type_guess": h["type_guess"], "reliable": h["reliable"],
                     "shape_source": s or "synthetic", "shape_res_mm": r[key]["res_mm"] if key else None,
                     "shape_cover": r[key]["cover"] if key else max(r["own"]["cover"], r["video_5"]["cover"]),
                     "suspect": bool(h["relief_max_cm"] < 0 or h["centroid"][1] - FY < 0.12),   # 바닥 근처·음수 돌출 = 매트 오검출 의심
                     "centroid_sim": to_sim(h["centroid"]).round(4).tolist(), "relief_max_cm": h["relief_max_cm"], "grip": h["grip"]})
    print("shape source:", {k: sum(m["shape_source"] == k for m in meta) for k in sorted({m["shape_source"] for m in meta})}, flush=True)

    # 2) CoACD 볼록 분해 (병렬)
    import hashlib
    os.makedirs(os.path.join(OUT, "coacd_cache"), exist_ok=True)
    jobs = []
    for m in solids:
        V = to_sim(m.vertices); key = hashlib.md5(V.round(5).tobytes() + m.faces.tobytes()).hexdigest()
        jobs.append((V, m.faces, os.path.join(OUT, "coacd_cache", key + ".npz")))
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        parts = pool.map(decompose, jobs, chunksize=1)

    assets, geoms = [], []
    TH = 0.02
    outline = json.load(open(PANJ, encoding="utf-8")) if PANJ else {}
    for i, p in pan.items():                                     # 벽 판: 판 평면 뒤로 2cm 두께
        if str(i) in outline:   # 실제 벽 윤곽(볼록 다각형) 기둥. extent 직사각형은 실제 벽보다 30% 넓다
            uv = np.array(outline[str(i)]["outline_uv_m"])
            top = p["origin"] + np.outer(uv[:, 0], p["x"]) + np.outer(uv[:, 1], p["y"])
            slab = trimesh.convex.convex_hull(to_sim(np.vstack([top, top - p["normal"] * TH])))
            slab.export(os.path.join(OUT, "meshes", f"panel{i}.stl"))
            assets.append(f'<mesh name="panel{i}" file="meshes/panel{i}.stl"/>')
            geoms.append(f'<geom name="panel{i}" type="mesh" mesh="panel{i}" material="wall" friction="0.6 .005 .0001"/>')
            continue
        R = A @ np.stack([p["x"], p["y"], p["normal"]], 1)
        c = to_sim(p["origin"] + p["x"] * np.mean(p["extent_x"]) + p["y"] * np.mean(p["extent_y"]) - p["normal"] * TH)
        hs = [np.ptp(p["extent_x"]) / 2, np.ptp(p["extent_y"]) / 2, TH]
        geoms.append(f'<geom name="panel{i}" type="box" size="{f3(hs)}" pos="{f3(c)}" quat="{f3(quat(R))}" material="wall" friction="0.6 .005 .0001"/>')
    for m, solid, pc in zip(meta, solids, parts):
        n = m["geom"]; rgba = COLOUR.get(m["colour"], ".9 .45 .15") + " 1"
        vis = trimesh.Trimesh(to_sim(solid.vertices), solid.faces); vis.export(os.path.join(OUT, "meshes", n + ".stl"))
        assets.append(f'<mesh name="{n}" file="meshes/{n}.stl"/>')
        geoms.append(f'<geom name="{n}" type="mesh" mesh="{n}" rgba="{rgba}" contype="0" conaffinity="0" group="1"/>')
        for j, (v, f) in enumerate(pc):
            trimesh.Trimesh(v, f).export(os.path.join(OUT, "meshes", f"{n}_c{j}.stl"))
            assets.append(f'<mesh name="{n}_c{j}" file="meshes/{n}_c{j}.stl" maxhullvert="32"/>')
            # 홀드 충돌은 손·발(conaffinity 4)과만. group 3 = 기본 화면에 안 보임
            geoms.append(f'<geom name="{n}_c{j}" type="mesh" mesh="{n}_c{j}" contype="4" conaffinity="0" group="3" friction="1.0 .005 .0001"/>')
        m["n_hulls"] = len(pc)

    xml = f"""<mujoco model="A1102">
  <compiler meshdir="." angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual><headlight ambient=".5 .5 .5" diffuse=".5 .5 .5"/><global offwidth="1280" offheight="960"/></visual>
  <asset>
    <material name="wall" rgba=".55 .55 .55 1"/>
    <material name="floor" rgba=".3 .35 .4 1"/>
    {chr(10).join('    ' + a for a in assets).strip()}
  </asset>
  <worldbody>
    <light pos="0 -4 5" dir="0 1 -1"/>
    <geom name="floor" type="plane" size="8 8 .1" material="floor"/>
    {chr(10).join('    ' + g for g in geoms).strip()}
  </worldbody>
</mujoco>
"""
    open(os.path.join(OUT, "wall_A1102.xml"), "w", encoding="utf-8").write(xml)
    json.dump({"frame": "sim = (x, -z, y - floor_y) of wall_frame, m", "floor_y_frame": FY,
               "geoms": "h### = 보이는 메시(충돌 없음), h###_c# = 충돌용 볼록 조각(group 3, 손발과만)", "holds": meta},
              open(os.path.join(OUT, "holds_meta.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("holds", len(meta), "hulls", sum(m["n_hulls"] for m in meta), "suspect", [m["id"] for m in meta if m["suspect"]])

if __name__ == "__main__":
    main()
