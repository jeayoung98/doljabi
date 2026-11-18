"""장면 로드·시작 접촉 확인·정면/비스듬히 렌더.

python -I check_scene.py <scene.xml> <out.png>
"""
import sys
import mujoco
import PIL.Image as I

X, PNG = sys.argv[1:3]
m = mujoco.MjModel.from_xml_path(X); d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
print("ngeom", m.ngeom, "nmesh", m.nmesh, "nbody", m.nbody, "ncon at start", d.ncon)
r = mujoco.Renderer(m, 480, 640)
cam = mujoco.MjvCamera(); cam.lookat[:] = [-1.0, 0.0, 2.0]; cam.distance = 8.5; cam.azimuth = 90; cam.elevation = -5
r.update_scene(d, cam); I.fromarray(r.render()).save(PNG)
cam.azimuth = 50; cam.elevation = -15; r.update_scene(d, cam); I.fromarray(r.render()).save(PNG.replace(".png", "_iso.png"))
print("saved", PNG)
