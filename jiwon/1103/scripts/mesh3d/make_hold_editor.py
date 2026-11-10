"""벽 메시(cm·벽 좌표) + 면별 홀드 번호 → 브라우저 편집기 한 파일 HTML.
입력은 export_wall_cm.py --flatten --panels --split 결과 (<name>.ply, <name>_facehold.npy).
사용: python make_hold_editor.py --ply editor/wall_cm_100k.ply --template hold_editor.html --out editor/hold_editor.html
"""
import argparse, base64, json, os
import numpy as np
import open3d as o3d

ap = argparse.ArgumentParser()
ap.add_argument("--ply", required=True); ap.add_argument("--facehold")
ap.add_argument("--template", required=True); ap.add_argument("--out", required=True); ap.add_argument("--title", default="벽 홀드 편집기")
a = ap.parse_args()
m = o3d.io.read_triangle_mesh(a.ply)
V = np.asarray(m.vertices, np.float32); F = np.asarray(m.triangles, np.uint32)
C = (np.asarray(m.vertex_colors) * 255).astype(np.uint8) if m.has_vertex_colors() else np.full((len(V), 3), 190, np.uint8)
L = np.load(a.facehold or os.path.splitext(a.ply)[0] + "_facehold.npy").astype(np.int16)
assert len(L) == len(F), (len(L), len(F))
b64 = lambda x: base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()
data = dict(title=a.title, nv=int(len(V)), nf=int(len(F)), pos=b64(V), idx=b64(F), col=b64(C), lab=b64(L),
            source=os.path.basename(a.ply))
html = open(a.template, encoding="utf-8").read().replace("/*DATA*/null", json.dumps(data))
open(a.out, "w", encoding="utf-8").write(html)
print("verts", len(V), "faces", len(F), "holds", int(L.max()), "->", a.out, round(len(html) / 2**20, 1), "MB")
