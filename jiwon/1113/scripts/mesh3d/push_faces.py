"""누르는 면 자동 추출: 홀드 메시의 겉면을 '보는 방향'이 비슷한 면끼리 묶어, 홀드마다 push_faces 로 넣는다. 사람 손이 안 들어가고 마찰 계수도 쓰지 않는다 (모양 정보만).
  묶는 법: 면 법선을 벽 쪽을 보는 면(벽에 붙은 뒷면)만 빼고 모아, 넓이가 가장 많이 몰린 방향부터 30° 안의 면을 한 묶음으로. 넓이가 전체의 4%(또는 8cm²) 아래로 내려가면 멈춤 (최대 6개).
  push_faces 한 항목 (넓이 큰 순):
    facing          면이 보는 쪽 (모든 홀드에 같은 기준): front 앞면 / up 윗면 / left 왼쪽 옆면 / right 오른쪽 옆면 / down 밑면   ← 아래 FACING 규칙
    normal          그 면이 보는 방향 (벽 좌표 단위 벡터, 넓이로 가중한 평균)
    push_dir        누르는 방향 = -normal (손바닥·발이 홀드에 거는 힘)
    area_cm2        넓이
    tilt_deg        기울기(중력 기준): normal 과 위쪽(중력 반대)의 각. 0 = 위를 보는 평평한 면(디딤판), 90 = 수직으로 선 면, 90 넘으면 아래를 봄
    need_friction_down  똑바로 아래로 누를 때 필요한 마찰 = tan(tilt_deg). 이 값이 마찰 계수보다 작아야 안 미끄러짐. 디딜 수 없는 면(85° 넘음)은 null
    wall_angle_deg  벽 기준: normal 과 그 홀드 주변 벽 법선의 각. 0 = 벽과 나란한 앞면, 90 = 벽에서 수직으로 솟은 옆·윗면
    spread_deg      묶음 안에서 법선이 평균에서 벗어난 정도 (크면 둥근 면, 작으면 평평한 면)
    center_cm       면의 가운데
    long_cm, short_cm  면의 긴 쪽·짧은 쪽 크기 (손이나 발이 올라가는지 가늠)
  FACING 규칙: 벽 기준 각이 45° 아래면 front. 아니면 중력 기준 기울기가 60° 아래면 up, 120° 위면 down, 그 사이면 벽 정면에서 봤을 때 왼쪽을 보면 left, 오른쪽이면 right.
  홀드에 같이 넣는 것: push_area_cm2 (누를 수 있는 겉면 넓이 합), push_note (면 방향을 바로잡은 뒤에도 불확실한 넓이가 10% 넘을 때)
  면 방향 바로잡기: 받은 3D 는 삼각형 감기가 뒤집힌 것이 섞여 있음 → 이어진 면끼리 감기를 맞춘 뒤, 덩어리마다 '홀드 가운데에서 바깥'과 맞는 쪽으로.
사용: python scripts/mesh3d/push_faces.py [--final out/mesh3d/bkred_1102/final_wall4/] [--problem 1102-01-P2 | all] [--check 확인그림.jpg]
  4번 벽 순서: export_wall4.py → apply_grips4.py → push_faces.py → zip_wall4.py
  확인 그림의 색은 넓이 순서가 아니라 facing (삼각형마다 같은 규칙으로 칠함): 앞면 회색 · 윗면 파랑 · 왼쪽 옆면 초록 · 오른쪽 옆면 주황 · 밑면 빨강
"""
import argparse, glob, json, os
import numpy as np, trimesh, cv2
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(); ap.add_argument("--final", default="out/mesh3d/bkred_1102/final_wall4_v3/"); ap.add_argument("--check", default=None)      # 11/13: 기본을 v3 로 (final_wall4/, final_wall4_v2/ 는 주하에게 준 것이라 건드리지 않음)
ap.add_argument("--problem", default="1102-01-P2", help="이 문제의 홀드에만 넣는다 (다른 홀드에서는 push_* 필드를 뺌). 'all' 이면 모든 홀드")
a = ap.parse_args(); D = a.final; CONE, MAXN = 30.0, 6
W = json.load(open(D + "sim_export/holds_wall_cm.json", encoding="utf-8")); up = np.array(W["wall"]["floor_plane"]["normal"], float); up /= np.linalg.norm(up)
ICO = trimesh.creation.icosphere(subdivisions=2).vertices; ICO = ICO / np.linalg.norm(ICO, axis=1, keepdims=True)
ang = lambda x, y: float(np.degrees(np.arccos(np.clip(np.dot(x, y), -1, 1))))
need_down = lambda t: round(float(np.tan(np.radians(t))), 2) if t < 85 else None      # 똑바로 아래(중력 방향)로 누를 때 필요한 마찰 = tan(기울기). 85° 넘으면 디딜 수 없는 면이라 null
FACE = [("front", "앞면", (205, 201, 192)), ("up", "윗면", (45, 115, 235)), ("left", "왼쪽 옆면", (55, 170, 90)), ("right", "오른쪽 옆면", (245, 150, 35)), ("down", "밑면", (220, 55, 70))]   # (이름, 한글, RGB)
FKO = {k: ko for k, ko, _ in FACE}


def facing_idx(N, wn):
    """법선(여러 개) → FACE 번호. 벽 기준 45° 안 = 앞면, 그 밖은 중력 기준 기울기로 윗면(<60°)·밑면(>120°), 사이는 왼쪽·오른쪽 옆면"""
    N = np.atleast_2d(N); v = up - (up @ wn) * wn; v /= np.linalg.norm(v); r = np.cross(v, wn)      # r = 벽 정면에서 봤을 때 오른쪽
    out = np.where(N @ r < 0, 2, 3); t = N @ up; out[t > np.cos(np.radians(60))] = 1; out[t < np.cos(np.radians(120))] = 4; out[(N @ wn) > np.cos(np.radians(45))] = 0
    return out


def oriented(path, wn, wp):
    """홀드 메시 → 삼각형 중심·넓이·바깥 법선 (뒤집힌 덩어리를 바로잡음), 바로잡은 뒤에도 가운데 기준과 안 맞는 넓이 비율"""
    m0 = trimesh.load(path, process=False); m = trimesh.Trimesh(m0.vertices, m0.faces, process=True)
    try: trimesh.repair.fix_winding(m)
    except Exception: pass
    F = np.asarray(m.faces).copy(); V = np.asarray(m.vertices); core = V.mean(0) - ((V.mean(0) - wp) @ wn) * wn      # 홀드 가운데를 벽면에 내린 점
    tri = V[F]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); A = np.linalg.norm(fn, axis=1) / 2; fn /= (2 * A[:, None] + 1e-12); fc = tri.mean(1)
    outw = ((fc - core) * fn).sum(1) > 0
    lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(F)) if len(m.face_adjacency) else np.zeros(len(F), int)
    for c in np.unique(lab):
        s = lab == c
        if A[s][outw[s]].sum() < 0.5 * A[s].sum(): fn[s] *= -1; outw[s] = ~outw[s]
    return fc, A, fn, V, F, 1 - float(A[outw].sum() / A.sum())


def faces_of(fc, A, fn, wn):
    keep = (fn @ wn) > -0.2; un = keep.copy(); tot = A[keep].sum(); out = []
    for k in range(MAXN):
        if un.sum() == 0: break
        S = ((fn[un] @ ICO.T) > np.cos(np.radians(25))).T @ A[un]; j = int(np.argmax(S))
        if S[j] < max(8.0, 0.04 * tot): break
        d = ICO[j]
        for _ in range(3):
            s = un & ((fn @ d) > np.cos(np.radians(CONE)))
            if not s.any(): break
            d = (fn[s] * A[s, None]).sum(0); d /= np.linalg.norm(d)
        s = un & ((fn @ d) > np.cos(np.radians(CONE)))
        if not s.any() or A[s].sum() < max(8.0, 0.04 * tot): break
        ar = A[s].sum(); c = (fc[s] * A[s, None]).sum(0) / ar; spread = float((np.degrees(np.arccos(np.clip(fn[s] @ d, -1, 1))) * A[s]).sum() / ar)
        e1 = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1); P2 = np.stack([(fc[s] - c) @ e1, (fc[s] - c) @ e2], 1)
        ev, evec = np.linalg.eigh(np.cov(P2.T, aweights=A[s]) if s.sum() > 2 else np.eye(2)); Q = P2 @ evec; ext = np.sort([np.ptp(np.percentile(Q[:, i], [2, 98])) for i in (0, 1)])
        out.append(dict(facing=FACE[int(facing_idx(d, wn)[0])][0], normal=np.round(d, 3).tolist(), push_dir=np.round(-d, 3).tolist(), area_cm2=round(float(ar), 1), tilt_deg=round(ang(d, up), 1), need_friction_down=need_down(ang(d, up)),
                        wall_angle_deg=round(ang(d, wn), 1), spread_deg=round(spread, 1), center_cm=np.round(c, 2).tolist(), long_cm=round(float(ext[1]), 1), short_cm=round(float(ext[0]), 1)))
        un &= ~s
    return sorted(out, key=lambda f: -f["area_cm2"]), keep, float(tot)


res, draw = {}, []
for h in W["holds"]:
    if a.problem == "any" and not h.get("problem_ids"): continue      # any = 어느 문제에든 든 홀드
    if a.problem not in ("all", "any") and a.problem not in (h.get("problem_ids") or []): continue
    wn = np.array(h["wall_normal"], float); wn /= np.linalg.norm(wn); wp = np.array(h["wall_point_cm"], float)
    fc, A, fn, V, F, wrong = oriented(D + h["file"], wn, wp); pf, keep, tot = faces_of(fc, A, fn, wn)
    res[h["hold_id"]] = dict(push_faces=pf, push_area_cm2=round(tot, 1), push_note="면 방향 불확실 %.0f%%" % (100 * wrong) if wrong > 0.1 else None)
    if a.check: draw.append((h, V, F, fn, keep, pf, wn, wp))
# ---- 벽: 판마다 방향·넓이·기울기 (손·발을 벽에 붙일 때 쓰는 면). 법선이 8° 안인 면끼리 한 판으로, 넓이 1% 넘는 것만
wm = trimesh.load(D + W["wall"]["mesh_wall"], process=False); tw = np.asarray(wm.triangles); nw = np.cross(tw[:, 1] - tw[:, 0], tw[:, 2] - tw[:, 0]); Aw = np.linalg.norm(nw, axis=1) / 2
nw /= (2 * Aw[:, None] + 1e-12); nw[nw[:, 2] < 0] *= -1; cw = tw.mean(1); ICO3 = trimesh.creation.icosphere(subdivisions=3).vertices; ICO3 = ICO3 / np.linalg.norm(ICO3, axis=1, keepdims=True)
panels, unw = [], np.ones(len(Aw), bool)
for _ in range(12):
    if not unw.any(): break
    S = ((nw[unw] @ ICO3.T) > np.cos(np.radians(8))).T @ Aw[unw]; d = ICO3[int(np.argmax(S))]
    for _ in range(3):
        s = unw & ((nw @ d) > np.cos(np.radians(8)))
        if not s.any(): break
        d = (nw[s] * Aw[s, None]).sum(0); d /= np.linalg.norm(d)
    s = unw & ((nw @ d) > np.cos(np.radians(8)))
    if not s.any() or Aw[s].sum() < 0.01 * Aw.sum(): break
    t_ = ang(d, up); c = (cw[s] * Aw[s, None]).sum(0) / Aw[s].sum()
    panels.append(dict(normal=np.round(d, 3).tolist(), push_dir=np.round(-d, 3).tolist(), area_cm2=round(float(Aw[s].sum())), tilt_deg=round(t_, 1), need_friction_down=need_down(t_), overhang_deg=round(t_ - 90, 1),
                       center_cm=np.round(c, 1).tolist(), x_range_cm=np.round(np.percentile(cw[s][:, 0], [2, 98])).tolist(), height_range_cm=np.round(np.percentile(cw[s] @ up, [2, 98]) - W["wall"]["floor_plane"]["offset_cm"]).tolist()))
    unw &= ~s
panels.sort(key=lambda p_: p_["x_range_cm"][0])
print("벽 판 %d장 (전체 넓이의 %.0f%%):" % (len(panels), 100 * (1 - Aw[unw].sum() / Aw.sum())) + " | ".join("x %d~%d 오버행 %+.0f° %.1fm²" % (p_["x_range_cm"][0], p_["x_range_cm"][1], p_["overhang_deg"], p_["area_cm2"] / 1e4) for p_ in panels))
for fn_ in [D + "sim_export/holds_wall_cm.json"] + sorted(glob.glob(D + "sim_export/problems/*.json")):
    J = json.load(open(fn_, encoding="utf-8")); J["wall"]["panels"] = panels
    for h in J["holds"]:
        r = res.get(h["hold_id"])
        for k_ in ("push_faces", "push_area_cm2", "push_note"): h.pop(k_, None)
        if r:
            h["push_faces"] = r["push_faces"]; h["push_area_cm2"] = r["push_area_cm2"]
            if r["push_note"]: h["push_note"] = r["push_note"]
    json.dump(J, open(fn_, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
n = [len(r["push_faces"]) for r in res.values()]
print("홀드 %d개에 누르는 면 %d개 (홀드당 %d~%d개, 없음 %d개), 면 방향 불확실 표시 %d개" % (len(res), sum(n), min(n), max(n), n.count(0), sum(bool(r["push_note"]) for r in res.values())))
for h in W["holds"]:
    if h["hold_id"] in res: print("  %-5s %-4s " % (h["hold_id"], h.get("source_id") or "") + " | ".join("%s %.0fcm² 기울기 %.0f° 벽과 %.0f°" % (FKO[f["facing"]], f["area_cm2"], f["tilt_deg"], f["wall_angle_deg"]) for f in res[h["hold_id"]]["push_faces"]))

if a.check and draw:      # 확인 그림: 홀드마다 벽 앞에서 본 모습. 색 = 면이 보는 쪽 (모든 홀드에 같은 기준, 삼각형마다 칠함). 번호·화살표 = 묶은 면과 그 면이 보는 방향
    font = lambda s_: ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf" if s_ > 15 else "C:/Windows/Fonts/malgun.ttf", s_); TW, TH = 400, 560; tiles = []
    for h, V, F, fn, keep, pf, wn, wp in draw:
        v = up - (up @ wn) * wn; v /= np.linalg.norm(v); u = np.cross(v, wn); X = np.stack([(V - wp) @ u, (V - wp) @ v, (V - wp) @ wn], 1)
        lo, hi = X[:, :2].min(0) - 3, X[:, :2].max(0) + 3; s = 380 / max(hi - lo); Wp, Hp = int((hi[0] - lo[0]) * s), int((hi[1] - lo[1]) * s); img = np.full((Hp, Wp, 3), 246, np.uint8)
        px = np.stack([(X[:, 0] - lo[0]) * s, (hi[1] - X[:, 1]) * s], 1); fi = facing_idx(fn, wn)
        for f in np.argsort(X[F].mean(1)[:, 2]):
            cv2.fillConvexPoly(img, px[F[f]].round().astype(np.int32), FACE[fi[f]][2] if keep[f] else (95, 95, 95))
        for k, f in enumerate(pf):
            c = np.array(f["center_cm"]) - wp; p = np.array([(c @ u - lo[0]) * s, (hi[1] - c @ v) * s]); d = np.array(f["normal"]); q = p + np.array([d @ u, -(d @ v)]) * 38
            cv2.arrowedLine(img, tuple(p.astype(int)), tuple(q.astype(int)), (20, 20, 20), 2, cv2.LINE_AA, tipLength=0.3); cv2.circle(img, tuple(p.astype(int)), 10, (255, 255, 255), -1); cv2.circle(img, tuple(p.astype(int)), 10, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.putText(img, str(k + 1), (int(p[0]) - 5, int(p[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 2, cv2.LINE_AA)
        t = Image.new("RGB", (TW, TH), "white"); t.paste(Image.fromarray(img[:400, :TW]), (0, 30)); dr = ImageDraw.Draw(t)
        dr.text((4, 3), "%s %s" % (h["hold_id"], h.get("source_id") or ""), font=font(18), fill=(0, 0, 0))
        for k, f in enumerate(pf):
            col = next(c for nm, _, c in FACE if nm == f["facing"]); y = 438 + 20 * k; dr.rectangle([4, y + 3, 16, y + 15], fill=col, outline=(90, 90, 90))
            dr.text((22, y), "%d %s · %dcm² · 기울기 %d° · 벽과 %d°" % (k + 1, FKO[f["facing"]], round(f["area_cm2"]), round(f["tilt_deg"]), round(f["wall_angle_deg"])), font=font(13), fill=(30, 30, 30))
        tiles.append(np.asarray(t))
    while len(tiles) % 5: tiles.append(np.full_like(tiles[0], 255))
    body = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]); head = Image.new("RGB", (body.shape[1], 64), "white"); dr = ImageDraw.Draw(head); x = 10
    dr.text((10, 4), "색 = 면이 보는 쪽 (모든 홀드에 같은 기준)", font=font(17), fill=(0, 0, 0))
    for nm, ko, c in FACE + [("back", "벽 쪽을 보는 뒷면 (계산에서 뺌)", (95, 95, 95))]:
        dr.rectangle([x, 36, x + 18, 54], fill=c, outline=(90, 90, 90)); dr.text((x + 24, 35), ko, font=font(14), fill=(30, 30, 30)); x += 46 + int(dr.textlength(ko, font=font(14)))
    dr.text((x + 20, 35), "앞면 = 벽과 45° 안 · 윗면 = 위쪽과 60° 안 · 밑면 = 위쪽과 120° 넘음 · 그 사이 = 옆면 | 화살표 = 묶은 면이 보는 방향", font=font(13), fill=(90, 90, 90))
    Image.fromarray(np.vstack([np.asarray(head), body])).save(a.check, quality=90)
