"""짝 맞추기 도구(match_tool.html, 서버의 /match)에 쓸 자료를 만든다: 우리 벽 정면 그림 + 받은 GLB 정면 그림(같은 위치·배율, GLB 마다 한 장) + 홀드/조각 윤곽.
받은 GLB 는 여러 개일 수 있다 (SRC). 조각 번호 = GLB 안의 번호 + 그 GLB 의 시작 번호 (왼쪽 0~, 오른쪽 100~).
읽는 것: final/relief_mesh.npz·viewer3d.json·sim_export/problems.json, tripo/<이름>_parts.npz (GLB 를 조각별로 푼 것), tripo/<이름>_T.npz (우리 벽 좌표로 맞춘 값), tripo/auto_pairs.json
쓰는 것: tripo/match_ours.jpg, tripo/match_glb_<키>.jpg, tripo/match_data.json
사용: python make_match_tool.py
"""
import json, os, numpy as np, cv2

B = "out/mesh3d/bkred_1102/"; T_ = B + "tripo/"; PX = 4.0                                 # 그림 1cm = 4px
SRC = [dict(key="L", name="wall_left", label="왼쪽 부분", base=0, skip=[70], wall=[71]),   # skip: 안 쓰는 조각(벽 밖 덩어리), wall: 벽 조각(그림에만, 짝짓기 대상 아님)
       dict(key="R", name="wall_right", label="오른쪽 부분", base=100, skip=[], wall=[])]
SRC = [s for s in SRC if os.path.exists(T_ + s["name"] + "_parts.npz")]
for s in SRC:
    G = np.load(T_ + s["name"] + "_parts.npz"); A = np.load(T_ + s["name"] + "_T.npz"); s["X"] = float(A["sc"]) * G["V"].astype(float) @ A["R"].T + A["t"]; s["F"] = G["F"]; s["P"] = G["P"]
M = np.load(B + "final/relief_mesh.npz"); V, F, L, C = M["V"].astype(float), M["F"], M["L"].astype(int), M["C"]; fl = L[F[:, 2]]
J = json.load(open(B + "final/viewer3d.json", encoding="utf-8")); H = {h["k"]: h for h in J["holds"]}; PJ = json.load(open(B + "final/sim_export/problems.json", encoding="utf-8"))["problems"]
allp = np.concatenate([s["X"][~np.isin(s["P"], s["skip"])][:, :2] for s in SRC] + [V[np.unique(F[fl > 0])][:, :2]])
x0, y0 = np.floor(allp.min(0) / 10) * 10 - 10; x1, y1 = np.ceil(allp.max(0) / 10) * 10 + 10
W, Hh = int((x1 - x0) * PX), int((y1 - y0) * PX); to_px = lambda p: np.stack([(p[..., 0] - x0) * PX, (y1 - p[..., 1]) * PX], -1)


def render(Vv, Ff, colf):                                          # 뒤에서부터 칠하는 정면 그림. 밝기는 면 기울기로
    tri = Vv[Ff]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-12
    sh = np.clip(np.abs(nrm @ np.array([-0.35, 0.45, 0.82])), 0, 1) * 0.75 + 0.25; im = np.full((Hh, W, 3), 245, np.uint8); p = to_px(tri).astype(np.int32)
    vis = (tri[:, :, 0].max(1) > x0) & (tri[:, :, 0].min(1) < x1) & (tri[:, :, 1].max(1) > y0) & (tri[:, :, 1].min(1) < y1)
    for j in np.argsort(tri[:, :, 2].mean(1)):
        if vis[j]: cv2.fillConvexPoly(im, p[j], tuple(int(v) for v in np.clip(colf[j] * sh[j], 0, 255)[::-1]))
    return im


def outline(tri2):                                                 # 삼각형들의 정면 윤곽 (cm)
    lo = tri2.reshape(-1, 2).min(0) - 2; hi = tri2.reshape(-1, 2).max(0) + 2; s = 3.0; n = np.ceil((hi - lo) * s).astype(int) + 1; im = np.zeros((n[1], n[0]), np.uint8)
    cv2.fillPoly(im, list(np.stack([(tri2[:, :, 0] - lo[0]) * s, (hi[1] - tri2[:, :, 1]) * s], 2).astype(np.int32)), 255); im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(im, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cs = [c for c in cs if cv2.contourArea(c) > 12]; out = []
    for c in sorted(cs, key=cv2.contourArea, reverse=True)[:4]:
        c = cv2.approxPolyDP(c, 1.2, True)[:, 0].astype(float); out.append(np.round(np.stack([lo[0] + c[:, 0] / s, hi[1] - c[:, 1] / s], 1), 1).tolist())
    return out


print("우리 벽 그리는 중…", flush=True); cv2.imencode(".jpg", render(V, F, C[F].mean(1).astype(float)), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(T_ + "match_ours.jpg")
pieces = []
for s in SRC:
    fp = s["P"][s["F"][:, 0]]; keep = ~np.isin(fp, s["skip"]); print(s["label"], "GLB 그리는 중… (면", int(keep.sum()), "개)", flush=True)
    cv2.imencode(".jpg", render(s["X"], s["F"][keep], np.where(np.isin(fp[keep], s["wall"])[:, None], [150.0, 150, 155], [228.0, 226, 220])), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(T_ + f"match_glb_{s['key']}.jpg")
    for i in range(int(s["P"].max()) + 1):
        if i in s["skip"] or i in s["wall"] or not (fp == i).any(): continue
        tri = s["X"][s["F"][fp == i]][:, :, :2]; pieces.append(dict(i=s["base"] + i, src=s["key"], c=np.round(tri.reshape(-1, 2).mean(0), 1).tolist(), size=np.round(np.ptp(tri.reshape(-1, 2), 0), 0).tolist(), poly=outline(tri)))
holds = []
for k in np.unique(fl):
    if k == 0 or k not in H or (fl == k).sum() < 8: continue
    tri = V[F[fl == k]][:, :, :2]; c = tri.reshape(-1, 2).mean(0)
    if not (x0 < c[0] < x1 and y0 < c[1] < y1): continue
    h = H[k]; holds.append(dict(k=int(k), id=h["hold_id"], src=h.get("source_id"), color=h["color"], problems=h["problem_ids"], c=np.round(c, 1).tolist(), poly=outline(tri)))
try: auto = [dict(k=r["k"], piece=r["piece"], iou=r["iou"]) for r in json.load(open(T_ + "auto_pairs.json", encoding="utf-8")) if r["iou"] >= 0.7 and r["d"] < 8]
except FileNotFoundError: auto = []
json.dump(dict(extent=[x0, x1, y0, y1], px=PX, size=[W, Hh], holds=holds, pieces=pieces, auto=auto, problems=[dict(id=p["problem_id"], name=p["name"]) for p in PJ],
               sources=[dict(key=s["key"], label=s["label"], image=f"match_glb_{s['key']}.jpg") for s in SRC]), open(T_ + "match_data.json", "w", encoding="utf-8"), ensure_ascii=False)
print("우리 홀드", len(holds), "개 (문제에 든 것", sum(1 for h in holds if h["problems"]), "), GLB 조각", {s["key"]: sum(1 for p in pieces if p["src"] == s["key"]) for s in SRC}, ", 그림", W, "x", Hh)
