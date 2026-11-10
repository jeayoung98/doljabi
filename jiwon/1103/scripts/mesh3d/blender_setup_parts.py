"""Blender 안에서 실행: export_wall_cm.py --split 결과(벽 + 홀드 PLY 들)를 물체별로 불러와 .blend 로 저장.
- 컬렉션: '벽', '홀드', '원본(비교용)'. 홀드는 물체마다 다른 색(화면 표시 전용)이라 구분이 쉽다.
사용: blender.exe --background --python blender_setup_parts.py -- <out.blend> <parts 폴더> [<원본.ply>]
"""
import sys, os, math, glob, colorsys
import bpy, mathutils

args = sys.argv[sys.argv.index("--") + 1:]
out, parts = args[0], args[1]; ref = args[2] if len(args) > 2 else None
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.system = "METRIC"; sc.unit_settings.scale_length = 0.01; sc.unit_settings.length_unit = "CENTIMETERS"

def coll(name):
    c = bpy.data.collections.new(name); sc.collection.children.link(c); return c

def load(path, c, color):
    bpy.ops.wm.ply_import(filepath=path)
    ob = bpy.context.selected_objects[0]
    for u in list(ob.users_collection): u.objects.unlink(ob)
    c.objects.link(ob)
    ob.name = os.path.splitext(os.path.basename(path))[0]
    ob.rotation_euler = (math.radians(90), 0, 0)          # y(위) → Blender Z(위)
    ob.color = color
    return ob

c_wall, c_hold = coll("벽"), coll("홀드")
load(os.path.join(parts, "wall.ply"), c_wall, (0.72, 0.72, 0.70, 1))
hs = sorted(glob.glob(os.path.join(parts, "hold_*.ply")))
for k, p in enumerate(hs):
    r, g, b = colorsys.hsv_to_rgb((k * 0.618) % 1.0, 0.55, 0.95)   # 이웃 홀드끼리 색이 겹치지 않게
    load(p, c_hold, (r, g, b, 1))
if ref:
    c_ref = coll("원본(비교용)"); o = load(ref, c_ref, (0.9, 0.9, 0.9, 1))
    bpy.context.view_layer.layer_collection.children["원본(비교용)"].hide_viewport = True

for scr in bpy.data.screens:
    for area in scr.areas:
        if area.type != "VIEW_3D": continue
        sp = area.spaces.active; r3 = sp.region_3d
        sp.clip_start, sp.clip_end = 1.0, 100000.0
        sp.shading.type = "SOLID"; sp.shading.color_type = "OBJECT"       # 물체 색으로 보기
        r3.view_location = (0, 0, 0); r3.view_distance = 900.0
        r3.view_rotation = mathutils.Euler((math.radians(90), 0, 0)).to_quaternion()
bpy.ops.object.select_all(action="DESELECT")
bpy.ops.wm.save_as_mainfile(filepath=out)
print("saved", out, "holds", len(hs))
