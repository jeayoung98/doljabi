"""추가분 2: 4번 벽 홀드를 '벽 위로 올라온 부분'만으로 다시 계산한 것. 전달분(final_wall4, 전달 zip)은 읽기만 하고, 결과는 따로 final_wall4_addendum2_clip/ 와 추가분 zip 에 쓴다.
  왜: 4번 벽은 홀드 높이를 맞추려고 조각을 벽 속으로 밀어 넣어 둔 것이다. 전달분의 parts/*.ply 는 '벽 속에 완전히 묻힌 삼각형'만 빼고 벽을 가로지르는 삼각형은 통째로 남겨서,
      벽 속 부분이 겉넓이 기준 홀드별 0~29% 섞여 있다. 누르는 면(push_faces)도 그 메시로 뽑아서 일부가 벽 속 면을 세고 있다 (특히 R7).
  하는 일:
    1. 홀드 84개 전부를 벽 표면에서 잘라 parts_clipped/<hold_id>.ply 로 (wallclip.py)
    2. 홀드마다 크기 값(가운데, 상자, 벽 위 최고 높이, 겉넓이, 잘린 비율)을 다시 계산
    3. 빨강 문제 홀드 10개의 누르는 면을 자른 메시로 다시 계산 (방식은 전달분과 똑같음. 아래 oriented·faces_of 는 push_faces.py 와 같은 코드)
  바뀌지 않는 것: 입구(grips), 문제, 중력, 바닥, 벽 판, 마찰
사용: python scripts/mesh3d/addendum2_clip.py
"""
import json, os, sys, time, zipfile
import numpy as np, trimesh, open3d as o3d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wallclip import WallSurface, clip_above

B = "out/mesh3d/bkred_1102/"; D = B + "final_wall4/"; OUT = B + "final_wall4_addendum2_clip/"; PID = "1102-01-P2"; BASEZIP = "1102-01_4번벽_빨강문제_시뮬전달.zip"
ZIP = "out/mesh3d/1102-01_4번벽_빨강문제_추가분2_벽위부분.zip"; TOP = "1102-01_wall4_addendum2_clip"; CONE, MAXN = 30.0, 6
P = json.load(open(D + f"sim_export/problems/{PID}.json", encoding="utf-8")); wall = P["wall"]; up = np.array(wall["floor_plane"]["normal"], float); up /= np.linalg.norm(up); off = wall["floor_plane"]["offset_cm"]
WS = WallSurface(D + wall["mesh_wall"]); ICO = trimesh.creation.icosphere(subdivisions=2).vertices; ICO = ICO / np.linalg.norm(ICO, axis=1, keepdims=True)
ang = lambda x, y: float(np.degrees(np.arccos(np.clip(np.dot(x, y), -1, 1)))); need_down = lambda t: round(float(np.tan(np.radians(t))), 2) if t < 85 else None
FACE = ["front", "up", "left", "right", "down"]; KO = dict(front="앞면", up="윗면", left="왼쪽 옆면", right="오른쪽 옆면", down="밑면")


def facing_idx(N, wn):
    N = np.atleast_2d(N); v = up - (up @ wn) * wn; v /= np.linalg.norm(v); r = np.cross(v, wn)
    out = np.where(N @ r < 0, 2, 3); t = N @ up; out[t > np.cos(np.radians(60))] = 1; out[t < np.cos(np.radians(120))] = 4; out[(N @ wn) > np.cos(np.radians(45))] = 0
    return out


def oriented(V, F, wn, wp):
    m = trimesh.Trimesh(V, F, process=True)
    try: trimesh.repair.fix_winding(m)
    except Exception: pass
    F = np.asarray(m.faces).copy(); V = np.asarray(m.vertices); core = V.mean(0) - ((V.mean(0) - wp) @ wn) * wn
    tri = V[F]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); A = np.linalg.norm(fn, axis=1) / 2; fn /= (2 * A[:, None] + 1e-12); fc = tri.mean(1); outw = ((fc - core) * fn).sum(1) > 0
    lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(F)) if len(m.face_adjacency) else np.zeros(len(F), int)
    for c in np.unique(lab):
        s = lab == c
        if A[s][outw[s]].sum() < 0.5 * A[s].sum(): fn[s] *= -1; outw[s] = ~outw[s]
    return fc, A, fn, 1 - float(A[outw].sum() / A.sum())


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
        out.append(dict(facing=FACE[int(facing_idx(d, wn)[0])], normal=np.round(d, 3).tolist(), push_dir=np.round(-d, 3).tolist(), area_cm2=round(float(ar), 1), tilt_deg=round(ang(d, up), 1), need_friction_down=need_down(ang(d, up)),
                        wall_angle_deg=round(ang(d, wn), 1), spread_deg=round(spread, 1), center_cm=np.round(c, 2).tolist(), long_cm=round(float(ext[1]), 1), short_cm=round(float(ext[0]), 1)))
        un &= ~s
    return sorted(out, key=lambda f: -f["area_cm2"]), float(tot)


os.makedirs(OUT + "parts_clipped", exist_ok=True); res = {}; cmp_rows = ""; nbig = 0
for h in P["holds"]:
    m = o3d.io.read_triangle_mesh(D + h["file"]); V, F = np.asarray(m.vertices), np.asarray(m.triangles); rgb = np.asarray(m.vertex_colors)[0] if m.has_vertex_colors() else np.array([0.6, 0.6, 0.6])
    a0 = float(trimesh.Trimesh(V, F, process=False).area); V2, F2 = V, F
    for _ in range(2): V2, F2 = clip_above(V2, F2, WS.sd(V2))
    mm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V2), o3d.utility.Vector3iVector(F2)); mm.vertex_colors = o3d.utility.Vector3dVector(np.tile(rgb, (len(V2), 1))); mm.compute_vertex_normals()
    o3d.io.write_triangle_mesh(OUT + "parts_clipped/" + h["hold_id"] + ".ply", mm, write_ascii=False)
    a1 = float(trimesh.Trimesh(V2, F2, process=False).area); sdv = WS.sd(V2)
    r = dict(file="parts_clipped/" + h["hold_id"] + ".ply", role=h["role"], source_id=h.get("source_id"), n_tris=int(len(F2)), n_tris_base=int(len(F)), area_cm2=round(a1), area_base_cm2=round(a0), cut_below_wall_ratio=round(1 - a1 / a0, 3),
             center_cm=np.round(V2.mean(0), 2).tolist(), bbox_min_cm=np.round(V2.min(0), 2).tolist(), bbox_max_cm=np.round(V2.max(0), 2).tolist(), top_above_wall_cm=round(float(sdv.max()), 1), lowest_above_wall_cm=round(float(sdv.min()), 1))
    if "push_faces" in h:
        wn = np.array(h["wall_normal"], float); wn /= np.linalg.norm(wn); fc, A, fn, wrong = oriented(V2, F2, wn, np.array(h["wall_point_cm"], float)); new, tot = faces_of(fc, A, fn, wn)
        r["push_faces"] = new; r["push_area_cm2"] = round(tot, 1); r["push_area_base_cm2"] = h["push_area_cm2"]
        if wrong > 0.1: r["push_note"] = "면 방향 불확실 %.0f%%" % (100 * wrong)
        used, parts = set(), []      # 전달분의 면과 견주기 (방향이 20° 안인 것끼리)
        for f in h["push_faces"]:
            j = min((k for k in range(len(new)) if k not in used), key=lambda k: ang(f["normal"], new[k]["normal"]), default=None)
            if j is not None and ang(f["normal"], new[j]["normal"]) < 20:
                used.add(j); g = new[j]; da = 100 * (g["area_cm2"] / f["area_cm2"] - 1); big = abs(da) > 20 or abs(g["tilt_deg"] - f["tilt_deg"]) > 8 or f["facing"] != g["facing"]; nbig += big
                parts.append("%s%s %d→%s%dcm²%s" % ("**" if big else "", KO[f["facing"]], round(f["area_cm2"]), "" if f["facing"] == g["facing"] else KO[g["facing"]] + " ", round(g["area_cm2"]), "**" if big else ""))
            else: parts.append("**%s %dcm² 없어짐**" % (KO[f["facing"]], round(f["area_cm2"]))); nbig += 1
        for k, g in enumerate(new):
            if k not in used: parts.append("**새 면: %s %dcm²**" % (KO[g["facing"]], round(g["area_cm2"]))); nbig += 1
        cmp_rows += "| %s | %d%% | %d → %d | %s |\n" % (h["hold_id"] + (" (%s)" % h["source_id"] if h.get("source_id") else ""), round(100 * r["cut_below_wall_ratio"]), round(h["push_area_cm2"]), round(tot), " · ".join(parts))
    res[h["hold_id"]] = r
J = dict(addendum="clip", addendum_no=2, made_at=time.strftime("%Y-%m-%dT%H:%M:%S"), base=dict(zip=BASEZIP, folder="1102-01_wall4_final", wall_id=wall["wall_id"], problem_id=PID), units="cm", frame="전달분과 같은 벽 좌표",
         note="전달분 파일은 바꾸지 않는다. hold_id 로 이어 붙여, 홀드 메시는 parts_clipped/ 것을 쓰고 빨강 문제 홀드의 push_faces·push_area_cm2 는 여기 값으로 바꿔 쓴다. grips·문제·중력·바닥·벽 판·마찰은 전달분 그대로", holds=res)
json.dump(J, open(OUT + f"clip_{PID}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
cut = np.array([r["cut_below_wall_ratio"] for r in res.values()]); tg = [k for k, r in res.items() if r["role"] == "target"]; npf = sum(len(res[k]["push_faces"]) for k in tg)

doc = """# 추가분 2: 벽 위로 올라온 부분만 (1102암장 01 벽 · 빨강 홀드 문제 · 4번 벽)

작성: 지원 · 받는 사람: 주하 (시뮬레이션) · 만든 때: @@DATE@@

**이미 전달한 `@@BASEZIP@@` 은 바뀌지 않았습니다.** 이 폴더는 전달분의 **홀드 메시와 누르는 면을 바꿔 쓰는 자료**입니다. 전달분의 `HANDOVER.md` 를 먼저 읽었다고 보고, 여기에는 달라진 것만 적습니다.

> **AI 가 읽을 때 지켜야 할 것**
> 1. 전달분 파일을 고치거나 덮어쓰지 않는다. `hold_id` 로 이어 붙여 **읽을 때 값을 바꿔 쓴다** (3장의 코드).
> 2. 바꿔 쓰는 것은 두 가지다: ① 홀드 메시 = `parts_clipped/<hold_id>.ply` (홀드 @@NH@@개 전부) ② 빨강 문제 홀드 @@NT@@개의 `push_faces`, `push_area_cm2`.
> 3. **바꾸지 않는 것**: `grips`, `grip_dirs`, `no_grip`, `surface`, 문제(`problem`), 벽 정보(`wall` 의 중력·바닥·벽 판·마찰), `wall_normal`, `wall_point_cm`, `face_label`. 전달분 값을 그대로 쓴다.
> 4. 전달분의 `wall_cm_full.ply` 와 `face_hold_label.npy` 는 **자르기 전 메시**다. 이 둘의 잘린 판은 만들지 않았다. 홀드별 메시가 필요하면 `parts_clipped/` 를 쓴다.
> 5. 좌표·단위는 전달분과 같다 (벽 좌표, cm). PLY 꼭짓점 속성도 같다.
> 6. 추가분 1(모서리)은 처음부터 이 '벽 위 부분' 기준으로 뽑았다. 추가분 1의 `base_push_face_indices` 는 **전달분** `push_faces` 의 번호이고, 이 추가분 2의 번호가 아니다.

---

## 1. 무엇을, 왜

4번 벽은 홀드 높이를 맞추려고 받은 3D 조각을 **벽 속으로 밀어 넣어** 놓은 것입니다. 벽 속에 묻힌 부분은 실제로는 없는 모양입니다.

전달분의 `parts/*.ply` 는 "벽 속에 완전히 묻힌 삼각형"만 빼고, **벽을 가로지르는 삼각형은 통째로 남겼습니다.** 그래서 벽 속 부분이 조금씩 섞여 있고, 그 메시로 뽑은 누르는 면도 일부가 벽 속 면을 세고 있었습니다.

| | 전달분 | 이 추가분 |
|---|---|---|
| 홀드 메시 | 완전히 묻힌 삼각형만 뺌. 벽 속 부분이 겉넓이 기준 0~@@CUTMAX@@% 남음 | **벽 표면에서 잘라** 벽 위 부분만 |
| 누르는 면 | 위 메시로 계산 | 자른 메시로 다시 계산 (방식은 같음) |

홀드 @@NH@@개의 잘린 비율: 0~2% @@C0@@개, 2~10% @@C1@@개, 10% 넘음 @@C2@@개 (가장 큰 것 @@CUTMAX@@%).

---

## 2. 파일

```
1102-01_wall4_addendum2_clip/
├─ HANDOVER_ADDENDUM_2_clip.md      이 문서
├─ clip_@@PID@@.json              홀드별 바꿔 쓸 값
└─ parts_clipped/<hold_id>.ply      벽 표면에서 자른 홀드 메시 (@@NH@@개)
```

`clip_@@PID@@.json` 의 `holds[hold_id]`:

| 필드 | 있는 홀드 | 타입 | 뜻 |
|---|---|---|---|
| `file` | 전부 | string | 자른 메시 경로 (이 폴더 기준). 전달분의 `file` 대신 씀 |
| `role`, `source_id` | 전부 | string | 전달분 값 (참고용) |
| `cut_below_wall_ratio` | 전부 | number | 벽 속이라 잘라 낸 겉넓이 비율 (0~1) |
| `area_cm2`, `area_base_cm2` | 전부 | number | 자른 뒤 / 전달분 메시의 겉넓이 |
| `n_tris`, `n_tris_base` | 전부 | number | 자른 뒤 / 전달분 메시의 삼각형 수 |
| `center_cm`, `bbox_min_cm`, `bbox_max_cm` | 전부 | [x, y, z] | 자른 메시로 다시 잰 가운데와 상자. 전달분의 같은 이름 필드 대신 쓸 수 있음 |
| `top_above_wall_cm` | 전부 | number | 벽 표면에서 가장 높이 올라온 곳 |
| `lowest_above_wall_cm` | 전부 | number | 가장 낮은 곳 (0 근처면 벽에 닿아 있음) |
| `push_faces`, `push_area_cm2` | 빨강 문제 홀드 @@NT@@개 | PushFace[], number | **전달분의 같은 이름 필드 대신 씀.** 형식은 전달분 `HANDOVER.md` 4-5 와 같음 |
| `push_area_base_cm2` | 빨강 문제 홀드 @@NT@@개 | number | 전달분의 `push_area_cm2` (비교용) |

---

## 3. 쓰는 법

전달분을 읽은 뒤 이 추가분의 값으로 바꿔 끼웁니다. 전달분 파일은 건드리지 않습니다.

```python
import json, numpy as np, trimesh
BASE = "1102-01_wall4_final/"                     # 전달분을 푼 폴더
ADD2 = "1102-01_wall4_addendum2_clip/"            # 이 추가분을 푼 폴더
J = json.load(open(BASE + "sim_export/problems/@@PID@@.json", encoding="utf-8"))
C = json.load(open(ADD2 + "clip_@@PID@@.json", encoding="utf-8"))
assert C["base"]["problem_id"] == J["problem"]["problem_id"] and {h["hold_id"] for h in J["holds"]} == set(C["holds"])

mesh_path = {}
for h in J["holds"]:                                # 메모리에서만 바꿔 끼움
    c = C["holds"][h["hold_id"]]
    mesh_path[h["hold_id"]] = ADD2 + c["file"]      # 홀드 메시: 자른 것
    for k in ("center_cm", "bbox_min_cm", "bbox_max_cm"): h[k] = c[k]
    if "push_faces" in c:                           # 빨강 문제 홀드: 누르는 면을 다시 계산한 값으로
        h["push_faces"], h["push_area_cm2"] = c["push_faces"], c["push_area_cm2"]

m = trimesh.load(mesh_path["H070"], process=False)
print("R7 자른 메시 삼각형", len(m.faces), "· 잘린 비율", C["holds"]["H070"]["cut_below_wall_ratio"])
r7 = next(h for h in J["holds"] if h["hold_id"] == "H070")
print("R7 누르는 면:", [(f["facing"], f["area_cm2"], f["tilt_deg"]) for f in r7["push_faces"]])
```

---

## 4. 누르는 면이 얼마나 달라졌나 (빨강 문제 홀드 @@NT@@개)

면 @@NPF_OLD@@개 → @@NPF@@개. **굵게** 쓴 것이 눈에 띄게 달라진 면입니다 (넓이 20% 넘게 변함, 기울기 8° 넘게 변함, 없어짐, 새로 생김). 모두 @@NBIG@@개입니다.

| 홀드 | 잘린 비율 | 누를 수 있는 겉넓이 (cm²) | 면별 변화 (전달분 → 이 추가분) |
|---|---|---|---|
@@CMP@@
- 가장 많이 바뀐 것은 **R7** 입니다. 메시의 @@R7CUT@@% 가 벽 속이었습니다.
- R6 은 벽 속 부분이 없어 그대로입니다.
- 큰 앞면은 거의 그대로이고, 달라진 것은 주로 벽 가까이에 있는 옆면·밑면·윗면의 넓이입니다.

---

## 5. 주의할 점

- 벽 표면 = 전달분의 `parts/wall.ply` 입니다. 가장 가까운 벽 삼각형의 평면을 기준으로 잘랐습니다. 벽 판이 꺾이는 자리 근처에서는 1~2cm 오차가 있을 수 있습니다 (`lowest_above_wall_cm` 이 음수로 조금 나오는 홀드).
- 볼륨 위에 얹힌 홀드는 볼륨이 아니라 **벽**을 기준으로 잘랐습니다. 볼륨 속으로 들어간 부분은 그대로 남아 있습니다.
- 입구(`grips`)는 사람이 벽 위에 보이는 면에 그은 것이라 다시 계산하지 않았습니다.
- 전달분의 홀드 크기 값(`width_cm`, `height_cm`, `protrusion_cm`)은 다시 계산하지 않았습니다. 벽 위 최고 높이는 `top_above_wall_cm` 을 쓰세요.
- 이미 충돌용 메시를 전달분의 `parts/*.ply` 로 만들었다면, 벽 속 부분은 벽에 가려 있어 충돌 결과에는 거의 영향이 없습니다. 다만 홀드의 부피나 무게중심을 메시에서 계산했다면 `parts_clipped/` 로 다시 하는 것이 맞습니다.

## 6. 다시 만드는 순서 (지원 쪽 참고)

`scripts/mesh3d/addendum2_clip.py` 하나. 전달분 폴더는 읽기만 합니다.
"""
RP = {"DATE": J["made_at"][:16].replace("T", " "), "BASEZIP": BASEZIP, "NH": len(res), "NT": len(tg), "PID": PID, "CUTMAX": round(100 * cut.max()), "C0": int((cut < 0.02).sum()), "C1": int(((cut >= 0.02) & (cut < 0.10)).sum()), "C2": int((cut >= 0.10).sum()),
      "NPF_OLD": sum(len(h["push_faces"]) for h in P["holds"] if "push_faces" in h), "NPF": npf, "NBIG": nbig, "CMP": cmp_rows, "R7CUT": round(100 * res["H070"]["cut_below_wall_ratio"])}
for k, v in RP.items(): doc = doc.replace("@@" + k + "@@", str(v))
assert "@@" not in doc, doc[doc.index("@@"):doc.index("@@") + 40]
open(OUT + "HANDOVER_ADDENDUM_2_clip.md", "w", encoding="utf-8").write(doc)
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for r_, _, fs in os.walk(OUT):
        for f in fs: z.write(os.path.join(r_, f), (TOP + "/" + os.path.relpath(os.path.join(r_, f), OUT)).replace("\\", "/"))
print("홀드 %d개를 벽 표면에서 자름 (잘린 비율 0~%d%%, 10%% 넘는 것 %d개) · 빨강 %d개의 누르는 면 %d개 (눈에 띄게 달라진 면 %d개) · zip %.1f MB" % (len(res), round(100 * cut.max()), int((cut >= 0.10).sum()), len(tg), npf, nbig, os.path.getsize(ZIP) / 2**20))
print("잘린 비율이 큰 홀드:", ", ".join("%s %d%%" % ((res[k]["source_id"] or k), round(100 * res[k]["cut_below_wall_ratio"])) for k in sorted(res, key=lambda k: -res[k]["cut_below_wall_ratio"])[:10]))
