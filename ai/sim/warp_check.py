"""MuJoCo Warp 로 N개 환경 병렬 처리량 측정.

CUDA_VISIBLE_DEVICES=3 python warp_check.py <scene.xml> 4096
"""
import sys, time
import numpy as np, mujoco, warp as wp, mujoco_warp as mjw
X, N = sys.argv[1], int(sys.argv[2])
m = mujoco.MjModel.from_xml_path(X); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
t = time.time(); mw = mjw.put_model(m); print(f"put_model {time.time() - t:.1f}s", flush=True)
# nconmax·njmax 는 환경 하나당 값. N 을 곱하면 put_data 가 수십 GB 를 잡고 멈춘다
dw = mjw.put_data(m, d, nworld=N, nconmax=40, njmax=200)
rng = np.random.default_rng(0)
q = np.tile(d.qpos, (N, 1)); q[:, :3] += rng.uniform(-.3, .3, (N, 3))
wp.copy(dw.qpos, wp.array(q.astype(np.float32)))
wp.copy(dw.ctrl, wp.array(rng.uniform(-.3, .3, (N, m.nu)).astype(np.float32)))
t = time.time(); mjw.step(mw, dw); wp.synchronize(); print(f"첫 step (컴파일) {time.time() - t:.1f}s")
with wp.ScopedCapture() as cap:
    mjw.step(mw, dw)
t = time.time()
for _ in range(500): wp.capture_launch(cap.graph)
wp.synchronize(); dt = time.time() - t
qp = dw.qpos.numpy()
print(f"N={N}: 500 step {dt:.2f}s -> {N * 500 / dt:,.0f} steps/s, 실시간의 {N * 500 * m.opt.timestep / dt:,.0f}배, nan {int(np.isnan(qp).any(1).sum())}")
