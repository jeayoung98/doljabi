"""Forward-dynamics check of one move: does the body actually do it with capped joint torques and real grips?

Hands / feet on holds are welded to a frictional pivot on the hold (twist above CONTACT_NM just rotates it,
score.build). The statically checked path (score.move frames) is laid out in time and followed by a whole-body
QP controller (wbc): every CTRL steps it solves for accelerations, joint torques and grip forces together —
hard: equations of motion, held limb ends do not accelerate, grip forces inside the friction cones and caps,
joint torques within limits; soft: the moving limb end follows its path, the centre of mass and the posture
follow the reference, and grip forces stay small and even (away from the cone edges). The motors apply the torques.
Every CHECK steps the motion that actually happened (M qacc + bias) is judged by the balance LP
(score.Sim.balance): if no valid grip-force split can produce it for GRACE seconds, the climber falls.
The moving limb is released when the reach starts and grabs when it comes within GRAB of the hold.
Success = no fall, the limb grabs, at rest on the new stance at the end.
"""
import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.interpolate import PchipInterpolator

from body import CONTACT_NM, LIMBS, cone

PRE, PREP_T, SETTLE_T, HOLD_T = 0.3, 0.8, 0.8, 0.6   # s: settle in, weight shift, stand up, hold at the end
GRAB = 0.04        # m: the moving limb must come this close to grab
HOME_T = 0.4       # s: extra time the limb may take at the hold to come within GRAB
GRACE = 0.1        # s: the motion must be impossible this long to count as a fall (filters one-step spikes)
CTRL, CHECK = 2, 5  # control every CTRL steps (250 Hz), judge every CHECK steps (100 Hz)
REST_V = 0.25      # m/s: pelvis speed counted as at rest at the end
FPS = 15           # recorded frames per second
# QP task weights and PD gains (1/s^2, 1/s). ponytail: hand-tuned on the dummy wall.
W_LIMB, KP_LIMB, KD_LIMB = 100.0, 100.0, 20.0     # moving hand / foot follows its path
W_COM, KP_COM, KD_COM = 20.0, 25.0, 10.0          # centre of mass follows the reference
W_POSE, KP_POSE, KD_POSE = 1.0, 16.0, 8.0         # every joint (and the root) follows the reference pose
# The reference pose fixes limb-end positions only, so a gripped hand / foot can never match its orientation;
# cap the asked-for accelerations so that leftover error cannot turn into full-strength corrections.
MAX_POSE_ACC, MAX_COM_ACC = 3.0, 1.5               # rad/s^2, m/s^2
W_TAU, W_FORCE = 1e-3, 1e-6                        # effort: torque / limit, grip force (N) -> even, small forces
CTRL_MARGIN = 0.9                                  # the controller keeps 10% off the cone, grip and twist caps


class WBC:
    """Whole-body QP controller. Variables: climber accelerations, hinge torques, cone-edge forces, grip moments."""

    def __init__(self, sim, d):
        self.sim, self.m, self.d = sim, sim.m, d
        self.cd = np.r_[0:6, sim.jr]                  # climber dofs (grip pivots excluded)
        self.nc, self.nu = len(self.cd), len(sim.jr)
        self.lim = sim.dof_lim[sim.jr]
        self.tau = np.zeros(self.nu)
        self.M = np.zeros((self.m.nv, self.m.nv))
        self.pelvis = self.m.body("c_pelvis").id

    def jac(self, site_id):
        m, d, nv = self.m, self.d, self.m.nv
        jp, jr, jdp, jdr = (np.zeros((3, nv)) for _ in range(4))
        mujoco.mj_jacSite(m, d, jp, jr, site_id)
        mujoco.mj_jacDot(m, d, jdp, jdr, d.site_xpos[site_id], m.site_bodyid[site_id])
        return jp[:, self.cd], jr[:, self.cd], jdp[:, self.cd], jdr[:, self.cd]

    def solve(self, held: dict, ref, moving=None):
        """held: limb -> hold for limbs on holds; ref: reference dict (qpos, qvel, com, vcom, site, vsite); moving: free limb or None.
        Returns joint torques (keeps the last ones if the QP fails)."""
        sim, m, d, cd, nc, nu = self.sim, self.m, self.d, self.cd, self.nc, self.nu
        qd = d.qvel[cd]
        mujoco.mj_fullM(m, d, self.M)
        Mc = self.M[np.ix_(cd, cd)]
        rows = d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        grips = d.efc_J.reshape(d.nefc, m.nv)[rows].T @ d.efc_force[rows]
        h = (d.qfrc_bias - d.qfrc_passive - (d.qfrc_constraint - grips))[cd]   # everything but motors and grips

        # contact columns: cone edges (force) and moments, per held limb
        Fcols, Mcols, edge_owner, cons = [], [], [], []
        for l in held:
            jp, jr, jdp, jdr = self.jac(m.site(f"c_{l}").id)
            axis, mu = sim.cone(l, held[l])
            E = cone(axis, CTRL_MARGIN * mu)
            Fcols.append(jp.T @ E.T)
            edge_owner += [l] * len(E)
            Mcols.append(jr.T)
            cons.append((np.vstack([jp, jr]), np.vstack([jdp, jdr])))
        F = np.hstack(Fcols) if Fcols else np.zeros((nc, 0))
        Mm = np.hstack(Mcols) if Mcols else np.zeros((nc, 0))
        nf, nm = F.shape[1], Mm.shape[1]
        n = nc + nu + nf + nm
        S = np.zeros((nc, nu))
        S[6:, :] = np.eye(nu)

        # cost: tasks on accelerations + effort
        P = np.zeros((n, n))
        q = np.zeros(n)

        def task(A, b, w):                            # w * |A qacc - b|^2
            P[:nc, :nc] += w * A.T @ A
            q[:nc] -= w * A.T @ b

        e = np.zeros(m.nv)
        mujoco.mj_differentiatePos(m, e, 1.0, d.qpos, ref["qpos"])
        task(np.eye(nc), np.clip(KP_POSE * e[cd] + KD_POSE * (ref["qvel"][cd] - qd), -MAX_POSE_ACC, MAX_POSE_ACC), W_POSE)
        jcom = np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, jcom, self.pelvis)
        com = d.subtree_com[self.pelvis]
        a_com = KP_COM * (ref["com"] - com) + KD_COM * (ref["vcom"] - jcom[:, cd] @ qd)
        task(jcom[:, cd], a_com * min(1.0, MAX_COM_ACC / (np.linalg.norm(a_com) + 1e-9)), W_COM)
        if moving:
            jp, _, jdp, _ = self.jac(m.site(f"c_{moving}").id)
            p = d.site_xpos[m.site(f"c_{moving}").id]
            b = KP_LIMB * (ref["site"][moving] - p) + KD_LIMB * (ref["vsite"][moving] - jp @ qd) - jdp @ qd
            task(jp, b, W_LIMB)
        P[nc:nc + nu, nc:nc + nu] += W_TAU * np.diag(1 / self.lim ** 2)
        P[nc + nu:nc + nu + nf, nc + nu:nc + nu + nf] += W_FORCE * np.eye(nf)
        P[nc + nu + nf:, nc + nu + nf:] += 1e-4 * np.eye(nm)
        P += 1e-8 * np.eye(n)

        # constraints: l <= A z <= u
        A_rows, lo, hi = [], [], []
        A_rows.append(np.hstack([Mc, -S, -F, -Mm]))   # M qacc + h = S tau + F lam + Mm mu
        lo.append(-h)
        hi.append(-h)
        # Held limb ends neither move nor turn (+ damp drift velocity), as the grip holds them until the twist
        # passes the pivot's cap; the twist they need is the moment variable, kept under the cap above.
        for J, Jd in cons:
            A_rows.append(np.hstack([J, np.zeros((6, nu + nf + nm))]))
            b = -Jd @ qd - 10.0 * (J @ qd)
            lo.append(b)
            hi.append(b)
        A_rows.append(np.eye(n)[nc:])                 # bounds on tau, lam, mu
        caps = np.r_[[CTRL_MARGIN * CONTACT_NM[l[1]] for l in held for _ in range(3)]] if held else np.zeros(0)
        lo.append(np.r_[-self.lim, np.zeros(nf), -caps])
        hi.append(np.r_[self.lim, np.full(nf, np.inf), caps])
        owner = np.array(edge_owner)
        for l in held:                                # hand pull <= grip (edges are unit vectors)
            if l[1] == "H":
                row = np.zeros(n)
                row[nc + nu:nc + nu + nf][owner == l] = 1
                A_rows.append(row[None])
                lo.append([0.0])
                hi.append([CTRL_MARGIN * sim.grip])
        A = sparse.csc_matrix(np.vstack(A_rows))
        solver = osqp.OSQP()
        solver.setup(sparse.csc_matrix(np.triu(P)), q, A, np.concatenate(lo), np.concatenate(hi),
                     verbose=False, eps_abs=1e-3, eps_rel=1e-3, max_iter=10000, polishing=True)
        res = solver.solve()
        # solved / solved inaccurate / out of iterations but nearly feasible (ill-conditioned: N, Nm and rad/s^2 mix)
        if res.info.status_val in (1, 2) or (res.info.status_val == 7 and res.info.prim_res < 1e-2):
            self.tau = res.x[nc:nc + nu]
        return self.tau


def run(sim, x0, stance, frames, limb, hold, reach_t, record=False):
    """Simulate one move from pose x0 holding `stance` (limb -> hold). frames = score.move frames
    (phases prepare / reach / settle). Returns a result dict."""
    m = sim.m
    d = mujoco.MjData(m)
    # time-lay the waypoints: start pose, prepare frames over PREP_T, reach frames over reach_t, settle over SETTLE_T
    groups = [[f["x"] for f in frames if f["phase"] == p] for p in ("prepare", "reach", "settle")]
    times, xs, t0 = [0.0, PRE], [x0, x0], PRE
    for group, span in zip(groups, (PREP_T, reach_t, SETTLE_T)):
        for i, x in enumerate(group, 1):
            times.append(t0 + span * i / len(group))
            xs.append(x)
        if group:
            t0 = times[-1]
    t_release = PRE + (PREP_T if groups[0] else 0)    # end of the weight shift
    t_arrive = t_release + reach_t
    t_end = times[-1] + HOLD_T
    keep = np.r_[True, np.diff(times) > 1e-9]
    xref = PchipInterpolator(np.array(times)[keep], np.array(xs)[keep], axis=0)
    act = [list(sim.hq).index(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(m.nu)]
    lim = m.actuator_ctrlrange[:, 1]
    pelvis = m.body("c_pelvis").id

    def pose(t):                                      # reference qpos, com and limb ends at script time t
        sim.set_x(xref(min(t, times[-1])))
        return sim.d.qpos.copy(), sim.d.subtree_com[pelvis].copy(), {l: sim.site(l).copy() for l in LIMBS}

    def reference(t, frozen):
        hstep = 0.01
        q0, c0, s0 = pose(t)
        qv = np.zeros(m.nv)
        if frozen or t + hstep > times[-1]:
            return {"qpos": q0, "qvel": qv, "com": c0, "vcom": np.zeros(3), "site": s0,
                    "vsite": {l: np.zeros(3) for l in LIMBS}}
        q1, c1, s1 = pose(t + hstep)
        mujoco.mj_differentiatePos(m, qv, hstep, q0, q1)
        return {"qpos": q0, "qvel": qv, "com": c0, "vcom": (c1 - c0) / hstep, "site": s0,
                "vsite": {l: (s1[l] - s0[l]) / hstep for l in LIMBS}}

    sim.set_x(x0)
    d.qpos[:] = sim.d.qpos
    mujoco.mj_forward(m, d)
    eq = {l: m.equality(f"grip_{l}").id for l in LIMBS}
    site = {l: m.site(f"c_{l}").id for l in LIMBS}
    mocap = {l: m.body_mocapid[m.body(f"grip_{l}").id] for l in LIMBS}
    pivot = {l: [m.joint(f"pivot_{l}{k}") for k in range(3)] for l in LIMBS}

    def grab(l):                                      # put the grip on the limb end as it is now, pivot unturned
        d.mocap_pos[mocap[l]] = d.site_xpos[site[l]]
        qt = np.zeros(4)
        mujoco.mju_mat2Quat(qt, d.site_xmat[site[l]])
        d.mocap_quat[mocap[l]] = qt
        for jn in pivot[l]:
            d.qpos[jn.qposadr[0]] = d.qvel[jn.dofadr[0]] = 0
        d.eq_active[eq[l]] = 1

    for l in LIMBS:
        d.eq_active[eq[l]] = 0
    for l in stance:
        grab(l)
    mujoco.mj_forward(m, d)
    wbc = WBC(sim, d)
    wbc.tau = sim.statics(x0, stance).get("tau", wbc.tau)   # start from the static holding torques, not zero
    held = set(stance)
    over, worst_t = 0.0, 0.0
    Mfull = np.zeros((m.nv, m.nv))
    target = sim.target(hold)
    out = {"ok": False, "why": "", "reach_t": reach_t, "frames": [], "max_ratio": 0.0}
    released = arrived = False

    def on_holds():                                   # limb -> hold for every limb gripping now
        return {l: (hold if l == limb and arrived else stance[l]) for l in sorted(held)}

    def snap(ratio):
        on = on_holds()
        return {"qpos": d.qpos.copy(), "contacts": on, "time": round(d.time, 2), "reach_t": reach_t,
                "ratio": 0.0 if ratio is None else float(ratio.max()),
                "worst": "-" if ratio is None else m.actuator(int(ratio.argmax())).name[2:]}

    step, next_rec, lag = 0, 0.0, 0.0
    v_check = d.qvel.copy()                            # velocity at the last judge step
    while d.time - lag < t_end:
        t = d.time - lag                              # script time (paused while the limb homes in)
        if not released and t >= t_release:
            d.eq_active[eq[limb]] = 0
            held.discard(limb)
            released = True
        homing = False
        if released and not arrived and t >= t_arrive:
            gap = np.linalg.norm(d.site_xpos[site[limb]] - target)
            if gap <= GRAB:
                grab(limb)
                held.add(limb)
                arrived = True
            elif lag < HOME_T:                        # hold the arrival pose a little longer and let it settle in
                lag += m.opt.timestep
                t, homing = t_arrive, True
            else:
                out["why"] = f"{limb} 목표 홀드 못 잡음 ({100 * gap:.0f} cm 떨어짐)"
                break
        if step % CTRL == 0:
            ref = reference(t, homing)
            if homing:                                # aim the limb straight at the hold while homing in
                ref["site"][limb] = target
            tau = wbc.solve(on_holds(), ref, limb if released and not arrived else None)
            d.ctrl[:] = np.clip(tau[act], -lim, lim)
        mujoco.mj_step(m, d)
        step += 1
        ratio = np.abs(d.actuator_force) / lim
        out["max_ratio"] = max(out["max_ratio"], float(ratio.max()))
        if step % CHECK == 0:
            # Judge the motion that happened, averaged over the CHECK window (the stiff grips ring at high
            # frequency; soft tissue absorbs such millisecond spikes), not the controller: can ANY valid grip-force split (full cones,
            # grip and twist caps) with joint torques within limits produce it?
            mujoco.mj_fullM(m, d, Mfull)
            rows = d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
            grips = d.efc_J.reshape(d.nefc, m.nv)[rows].T @ d.efc_force[rows]
            acc = (d.qvel - v_check) / (CHECK * m.opt.timestep)
            v_check = d.qvel.copy()
            need = Mfull @ acc + d.qfrc_bias - d.qfrc_passive - (d.qfrc_constraint - grips)
            r = sim.balance(d, on_holds(), need, 1.0) if held else {"t": np.inf, "worst": "그립 없음"}
            over = over + CHECK * m.opt.timestep if r["t"] > 1 else 0.0
            worst_t = max(worst_t, r["t"])
            if over >= GRACE:
                out["why"] = (f"떨어짐 {t:.2f}s: 손발 {''.join(sorted(held))}로 지금 움직임을 못 버팀 "
                              f"({r['worst']}, t={r['t'] if np.isfinite(r['t']) else '∞'})")
                for l in list(held):
                    d.eq_active[eq[l]] = 0
                held.clear()
                break
        if record and t >= next_rec:
            out["frames"].append(snap(ratio))
            next_rec += 1 / FPS
    else:
        v = np.linalg.norm(d.qvel[:3])
        if v > REST_V:
            out["why"] = f"끝에서 멈추지 못함 (골반 {v:.2f} m/s)"
        else:
            out["ok"] = True
    out["worst_t"] = round(float(worst_t), 2) if np.isfinite(worst_t) else float("inf")
    if record and out["why"]:                         # show a short fall after letting go
        d.ctrl[:] = 0
        for _ in range(int(0.6 / m.opt.timestep)):
            mujoco.mj_step(m, d)
            if d.time >= next_rec:
                out["frames"].append(snap(None))
                next_rec += 1 / FPS
    return out
