"""H200 주피터에서 MJX 병렬 실행 확인: 장면 로드 → N개 환경 동시에 1초 시뮬레이션 → 처리량.

주피터 터미널에서:
    pip install -q mujoco mujoco-mjx "jax[cuda12]"
    python mjx_check.py a1102/scene_M.xml 4096
"""
import sys, time
import numpy as np
import mujoco
import jax, jax.numpy as jp
from mujoco import mjx

X, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4096
print("jax devices", jax.devices())
m = mujoco.MjModel.from_xml_path(X)
mx = mjx.put_model(m)
d0 = mjx.put_data(m, mujoco.MjData(m))

# 환경마다 골반 위치를 조금씩 흔들고 관절에 무작위 토크
key = jax.random.PRNGKey(0)
k1, k2 = jax.random.split(key)
dq = jax.random.uniform(k1, (N, 3), minval=-0.3, maxval=0.3)
ctrl = jax.random.uniform(k2, (N, m.nu), minval=-0.3, maxval=0.3)
batch = jax.vmap(lambda a, c: d0.replace(qpos=d0.qpos.at[:3].add(a), ctrl=c))(dq, ctrl)

@jax.jit
def run(d):
    def body(d, _):
        return jax.vmap(mjx.step, in_axes=(None, 0))(mx, d), None
    d, _ = jax.lax.scan(body, d, None, length=500)   # 0.002 s × 500 = 1 s
    return d

t = time.time(); out = run(batch); jax.block_until_ready(out.qpos); t1 = time.time() - t
t = time.time(); out = run(batch); jax.block_until_ready(out.qpos); t2 = time.time() - t
print(f"N={N}: 컴파일 포함 {t1:.1f}s, 실행 {t2:.2f}s → {N * 500 / t2:,.0f} steps/s, 실시간의 {N / t2:,.0f}배")
print("nan 환경", int(jp.isnan(out.qpos).any(1).sum()), "/", N)
