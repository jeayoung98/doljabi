"""벽을 정면(벽 좌표 -z 방향으로 봄)에서 정사영으로 그린다 → 아웃라인 도구(outline_tool.html) 배경.
- front_photo.jpg : 사진색. --cloud 를 주면 원본 점구름(촘촘함)으로, 없으면 메시로 그림
- front_seg.png   : 현재 홀드 분류 (빨강 = 문제 홀드, 그 외 색 = 다른 홀드, 회색 = 벽)
- front_outlines.json: 홀드마다 정면에서 본 외곽선 (cm, 0.5cm 단순화). 아웃라인 도구가 선으로 그리고 고치기 시작점으로 씀
- front_frame.json: 픽셀 (u, v) ↔ 벽 cm:  x = x0 + u / ppc,  y = y1 - v / ppc
사용: python render_front.py <final 폴더> [--ppc 3] [--cloud merged_photo_video.ply --frame frame.json]
"""
import argparse, json, numpy as np, cv2, trimesh, open3d as o3d

ap = argparse.ArgumentParser(); ap.add_argument("final"); ap.add_argument("--ppc", type=float, default=3.0)
ap.add_argument("--cloud"); ap.add_argument("--frame")
a = ap.parse_args(); D = a.final.rstrip("/") + "/"; ppc = a.ppc
M = trimesh.load(D + "wall_cm_full.ply", process=False); lab = np.load(D + "face_hold_label.npy")
V = np.asarray(M.vertices); F = np.asarray(M.faces); C = np.asarray(M.visual.vertex_colors[:, :3])
x0, y0 = V[:, 0].min() - 5, V[:, 1].min() - 5; x1, y1 = V[:, 0].max() + 5, V[:, 1].max() + 5
W_, H_ = int((x1 - x0) * ppc), int((y1 - y0) * ppc)
uv = np.stack([(V[:, 0] - x0) * ppc, (y1 - V[:, 1]) * ppc], 1)
order = np.argsort(V[F][:, :, 2].mean(1))                 # 벽 안쪽(낮은 z)부터 → 튀어나온 면이 위에 그려짐
img = np.full((H_, W_, 3), 255, np.uint8); seg = np.full((H_, W_, 3), 255, np.uint8); labr = np.zeros((H_, W_), np.int32)
H = {int(h["hold_id"][1:]): h for h in json.load(open(D + "sim_export/holds_wall_cm.json", encoding="utf-8"))["holds"]}
pal = np.random.default_rng(1).uniform(80, 230, (lab.max() + 1, 3)).astype(int)
for f in order:
    pts = np.round(uv[F[f]] * 16).astype(np.int32)
    cv2.fillConvexPoly(img, pts, C[F[f]].mean(0).astype(int)[::-1].tolist(), cv2.LINE_AA, 4)
    k = lab[f]; sc = [200, 200, 200] if k == 0 else ([40, 40, 230] if H[k]["problem_ids"] else pal[k].tolist())
    cv2.fillConvexPoly(seg, pts, sc, cv2.LINE_8, 4); cv2.fillConvexPoly(labr, pts, int(k), cv2.LINE_8, 4)

if a.cloud:                                               # 점구름: 픽셀마다 가장 앞(z 큰) 점의 색, 빈 픽셀은 주변으로 메움
    fr = json.load(open(a.frame, encoding="utf-8"))
    R = np.array([fr["right_world"], fr["up_world"], fr["plane_normal_world"]])
    pc = o3d.io.read_point_cloud(a.cloud); P = (np.asarray(pc.points) - fr["plane_point_world"]) @ R.T * fr["cm_per_unit"] - fr["origin_offset_cm"]
    Cp = (np.asarray(pc.colors) * 255).astype(np.uint8)
    u = ((P[:, 0] - x0) * ppc).astype(int); v = ((y1 - P[:, 1]) * ppc).astype(int)
    ok = (u >= 0) & (u < W_) & (v >= 0) & (v < H_) & (P[:, 2] > -150) & (P[:, 2] < 150); u, v, P, Cp = u[ok], v[ok], P[ok], Cp[ok]
    o = np.argsort(P[:, 2]); pim = img.copy(); hit = np.zeros((H_, W_), np.uint8)
    pim[v[o], u[o]] = Cp[o][:, ::-1]; hit[v[o], u[o]] = 1               # 뒤에 쓴(앞쪽) 점이 남음
    region = cv2.morphologyEx(hit, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))   # 점 사이 작은 틈만 메움
    pim = cv2.inpaint(pim, ((region > 0) & (hit == 0)).astype(np.uint8), 3, cv2.INPAINT_TELEA)
    img = np.where(region[..., None] > 0, pim, img)                    # 점이 없는 큰 빈 곳은 메시 색 그대로
    print("점", int(ok.sum()), "채운 픽셀 %.0f%%" % (100 * hit.sum() / max(1, region.sum())))
cv2.imwrite(D + "front_photo.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92]); cv2.imwrite(D + "front_seg.png", seg)
outl = {}                                                  # 홀드 외곽선 (정면, 맨 앞에 보이는 면 기준)
for k, h in H.items():
    m = (labr == k).astype(np.uint8)
    if not m.any(): continue
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cs = sorted(cs, key=cv2.contourArea, reverse=True)
    polys = []
    for c in cs:
        if cv2.contourArea(c) < max(20, 0.15 * cv2.contourArea(cs[0])): continue
        c = cv2.approxPolyDP(c, 0.5 * ppc, True)[:, 0].astype(float)
        polys.append(np.round(np.stack([x0 + c[:, 0] / ppc, y1 - c[:, 1] / ppc], 1), 2).tolist())
    outl[h["hold_id"]] = dict(polys_cm=polys, problem_ids=h["problem_ids"], source_id=h["source_id"], color=h["color"])
json.dump(outl, open(D + "front_outlines.json", "w", encoding="utf-8"), ensure_ascii=False)
print("외곽선", len(outl), "홀드")
json.dump(dict(ppc=ppc, x0=x0, y1=y1, width=W_, height=H_, note="x_cm = x0 + u/ppc, y_cm = y1 - v/ppc"), open(D + "front_frame.json", "w"), indent=1)
print(W_, H_)
