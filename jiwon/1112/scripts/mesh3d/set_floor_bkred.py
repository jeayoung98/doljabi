"""01 벽(검정·빨강): 원본 점 구름에 찍힌 바닥 매트 면 → 중력 방향과 바닥 높이를 sim_export 의 wall 정보에 넣는다.

매트는 수평이므로 매트 면의 법선 = 위쪽(중력 반대).
  검산: 이 방향으로 재면 z=0 주 벽판 10.1°, 왼쪽 큰 판 22.9° 오버행, 두 판 사이 31.3°. LiDAR 는 10.8°, 23.0°, 30.9°.
  (예전 값 [0, -0.92, 0.39] 는 왼쪽 판의 23° 를 z=0 판에 잘못 붙인 것이라 13° 틀렸음)
넣는 값 (wall): gravity_unit_in_wall_frame, floor_plane {normal, offset_cm} — 점 X 의 바닥에서 높이 = normal·X - offset_cm
  floor_y_cm 은 y 가 수직인 벽에서만 쓰므로 이 벽은 null 그대로.
'반영'(apply_relief.py)은 wall 정보를 그대로 이어 쓰므로 한 번만 돌리면 된다.
사용: python scripts/mesh3d/set_floor_bkred.py
"""
import glob, json, os, zipfile
import numpy as np, open3d as o3d

W = "out/mesh3d/bkred_1102/"; D = W + "final/"; ZIP = "out/mesh3d/1102-01_검정빨강벽_시뮬전달_우리3D.zip"
fr = json.load(open(D + "frame.json", encoding="utf-8"))
Rf = np.array([fr["right_world"], fr["up_world"], fr["plane_normal_world"]])
P = (np.asarray(o3d.io.read_point_cloud(W + "merged_photo_video.ply").points) - fr["plane_point_world"]) @ Rf.T * fr["cm_per_unit"] - fr["origin_offset_cm"]

# 벽 아래쪽 점에서 평면을 차례로 찾아, 위를 보는 면(= 매트)을 고른다
o3d.utility.random.seed(0)
low = P[(P[:, 1] < -150) & (np.abs(P[:, 0]) < 450)]; rest = np.arange(len(low)); M = None
for _ in range(15):
    pm, inl = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(low[rest])).segment_plane(1.5, 3, 3000)
    n = np.array(pm[:3]); n /= np.linalg.norm(n)
    if abs(n[1]) > 0.9: M = low[rest][inl]; break
    rest = np.delete(rest, inl)
assert M is not None, "매트 면을 못 찾음"
for _ in range(40):                                      # 2cm 안의 점으로 다시 맞춤 (점 집합이 안 바뀔 때까지 → 돌릴 때마다 같은 값)
    c = M.mean(0); up = np.linalg.svd(M - c, full_matrices=False)[2][2]; up *= np.sign(up[1]); M2 = low[np.abs((low - c) @ up) < 2.0]
    if len(M2) == len(M): break
    M = M2
c = M.mean(0); up = np.linalg.svd(M - c, full_matrices=False)[2][2]; up *= np.sign(up[1])
up = up.round(3); off = round(float(c @ up))             # 소수 셋째 자리·1cm 로 끊어, 돌릴 때마다 같은 값이 나오게 함 (정확도는 약 1.5°·2cm)
print("매트 점 %d개, 평면에서 벗어난 정도 %.2f cm, 넓이 x %.0f~%.0f z %.0f~%.0f" % (len(M), ((M - c) @ up).std(), M[:, 0].min(), M[:, 0].max(), M[:, 2].min(), M[:, 2].max()))
print("위쪽", up.round(4), "· z=0 주 벽판 오버행 %.1f° · 좌우 기울기 %.1f° · 바닥 offset %.1f cm" % (np.degrees(np.arcsin(-up[2])), np.degrees(np.arctan2(up[0], up[1])), off))

grav = (-up).tolist(); fp = dict(normal=up.tolist(), offset_cm=off, note="바닥(매트 윗면) = normal·X = offset_cm. 점 X 의 바닥에서 높이(cm) = normal·X - offset_cm")
note = "원본 점 구름에 찍힌 바닥 매트 면에서 구함 (매트 법선 = 위쪽). z=0 주 벽판은 약 10° 오버행, 왼쪽 큰 판은 약 23° 오버행"
J = json.load(open(D + "sim_export/holds_wall_cm.json", encoding="utf-8"))
old = J["wall"].get("gravity_unit_in_wall_frame")
for f in [D + "sim_export/holds_wall_cm.json"] + sorted(glob.glob(D + "sim_export/problems/*.json")):
    j = json.load(open(f, encoding="utf-8")); w = j["wall"]
    w["gravity_unit_in_wall_frame"] = grav; w["gravity_note"] = note; w["floor_y_cm"] = None; w["floor_plane"] = fp
    json.dump(j, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for f in glob.glob(W + "sim_export/*_wall_cm.json"):     # 예전 내보내기 폴더에 남은 값도 같이 고침
    j = json.load(open(f, encoding="utf-8"))
    if "gravity_unit_in_wall_frame" in j: j["gravity_unit_in_wall_frame"] = grav; j["gravity_note"] = note; json.dump(j, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("중력", old, "→", grav)

hs = {h["hold_id"]: np.array(h["center_cm"]) @ up - off for h in J["holds"]}
for p in json.load(open(D + "sim_export/problems.json", encoding="utf-8"))["problems"]:
    for k in ("start_hold_ids", "top_hold_ids"):
        for hid in p.get(k) or []: print("  %s %s %s: 바닥에서 %.0f cm" % (p["problem_id"], k[:-9], hid, hs[hid]))

with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:      # apply_relief.py 와 같은 규칙으로 묶음
    for r, _, fs_ in os.walk(D):
        for f in fs_:
            if f in ("relief_mesh.npz", "viewer3d.bin", "viewer3d.json", "relief_applied.json", "holds_meta_base.json", "relief_vlabels.u16", "build_id.txt"): continue
            z.write(os.path.join(r, f), os.path.join("1102-01_final", os.path.relpath(os.path.join(r, f), D)))
print("zip %.1f MB" % (os.path.getsize(ZIP) / 2**20))
