"""Blender 안에서 실행: 벽 메시 PLY 들을 불러와 cm 단위로 보이게 설정하고 .blend 로 저장.
사용: blender.exe --background --python blender_setup.py -- <out.blend> <a.ply> [<b.ply> ...]
PLY 좌표는 x=오른쪽, y=위, z=벽 밖 (cm). Blender 는 Z 가 위라서 X 축으로 90° 돌려 세운다.
"""
import sys, os, math
import bpy

args = sys.argv[sys.argv.index("--") + 1:]
out, plys = args[0], args[1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.system = "METRIC"; sc.unit_settings.scale_length = 0.01; sc.unit_settings.length_unit = "CENTIMETERS"
for k, p in enumerate(plys):
    bpy.ops.wm.ply_import(filepath=p)
    ob = bpy.context.selected_objects[0]
    ob.name = os.path.splitext(os.path.basename(p))[0]
    ob.rotation_euler = (math.radians(90), 0, 0)          # y(위) → Blender Z(위)
    hide = k > 0 and os.environ.get("BLEND_SHOW_ALL") != "1"   # 기본: 첫 번째만 보이게 (BLEND_SHOW_ALL=1 이면 모두)
    ob.hide_set(hide); ob.hide_render = hide
# 열자마자 벽 전체가 정면으로 보이게 (벽은 수백 cm 라 기본 화면 거리 10 으로는 안 보임)
import mathutils
for scr in bpy.data.screens:
    for area in scr.areas:
        if area.type != "VIEW_3D": continue
        sp = area.spaces.active; r3 = sp.region_3d
        sp.clip_start, sp.clip_end = 1.0, 100000.0
        r3.view_location = (0, 0, 0); r3.view_distance = 900.0
        r3.view_rotation = mathutils.Euler((math.radians(90), 0, 0)).to_quaternion()   # 정면 (숫자패드 1)
        r3.view_perspective = "PERSP"
bpy.ops.wm.save_as_mainfile(filepath=out)
print("saved", out)
