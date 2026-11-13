"""Blender 안에서 실행: 02.b벽 final/parts (wall_video_light, wall_lidar, hold_001~011) 를 물체별로 불러와 wall_edit.blend 로 저장.
11/09 에 만든 파일과 같은 구성(물체 이름, cm 단위, x 90도 회전 = y 위 → Blender Z 위). 화면은 찍힌 색(정점 색)으로 보이게 둔다.
사용: blender.exe --background --python blender_setup_b.py -- <out.blend> <parts 폴더>
"""
import sys, os, math, glob
import bpy, mathutils

out, parts = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.system = "METRIC"; sc.unit_settings.scale_length = 0.01; sc.unit_settings.length_unit = "CENTIMETERS"
files = sorted(glob.glob(os.path.join(parts, "hold_0*.ply"))) + [os.path.join(parts, "wall_lidar.ply"), os.path.join(parts, "wall_video_light.ply")]
for p in files:
    bpy.ops.wm.ply_import(filepath=p)
    ob = bpy.context.selected_objects[0]; ob.name = os.path.splitext(os.path.basename(p))[0]
    ob.rotation_euler = (math.radians(90), 0, 0)
    print("OBJ", ob.name, len(ob.data.polygons), [a.name for a in ob.data.color_attributes])
for scr in bpy.data.screens:
    for area in scr.areas:
        if area.type != "VIEW_3D": continue
        sp = area.spaces.active; r3 = sp.region_3d
        sp.clip_start, sp.clip_end = 1.0, 100000.0
        if sp.shading.type == "SOLID": sp.shading.color_type = "VERTEX"
        r3.view_location = (150, 0, 150); r3.view_distance = 900.0
        r3.view_rotation = mathutils.Euler((math.radians(90), 0, 0)).to_quaternion()
bpy.ops.object.select_all(action="DESELECT")
bpy.ops.wm.save_as_mainfile(filepath=out)
print("saved", out, "objects", len(files))
