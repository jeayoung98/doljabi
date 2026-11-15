"""Coarse physics veto (11/10). Rejects only moves that clearly cannot work; real moves should nearly all pass.

The body is a free torso, not a posture. Per stance (contacts = limbs on a hold or on the wall):
  reach   - some torso placement puts every contact within reach. The hip centre h may be anywhere on the wall
            plane, the trunk may lean (in-plane angle PHIS) and shorten (TRUNK_MIN..TRUNK, side-on / crouched).
            Hands reach R_HAND from the shoulder centre, feet R_FOOT from the hip centre (99th percentile of real
            poses in the image plane, so twisting, crossing and leaning out are included).
            Circles are replaced by circumscribed polygons, so reach is linear and slightly lenient.
  balance - with that same torso (COM between hip and shoulder centre, COM_D off the wall) contact forces exist
            that hold the body against gravity:
              hand on a hold : |f| per axis <= s * CAP (pull-in / sideways / up), down to -UNDER * s * CAP (undercling)
              foot on a hold : stands on it (f_z >= 0), friction MU_HOLD sideways and pulling in
              hand / foot on the wall : only pushes, friction MU_PALM / MU_WALL
              holds resist a small moment (M_HAND / M_FOOT), so a stance does not spin on two points; a foot on a
              hold carries load out to HOLD_D off the wall (standing on it / hanging under it, not a point at the wall)
            s = largest hand load in body weights per axis, minimised; s <= 1 passes. No joint torques at all.
One LP per lean angle (hip position, trunk length, COM position and forces are all LP variables).
Move = release (A minus the moving limbs, judged only if >= 2 contacts stay; fewer = dynamic, not judged) + stance B.
Units: arm units (1 = this person's shoulder-wrist length), image axes (x right, y down) -> wall X = x, Z = -y;
forces in body weights.
A limb in the air is only a missing contact here (the labels say 'air', not 'flag'). Tried 11/10: adding the flagged leg's mass to the COM
changes nothing, because the torso is free to shift and absorbs it. So this check cannot tell a useful flag from a
useless one; whether to flag comes from the candidate model (what people did), see eff_rank.py.
ponytail: flat vertical wall, holds as points, one set of reach limits from all climbers scaled by arm length,
  no path between A and B (the torso may move anywhere between stances).
"""
import numpy as np
from scipy.optimize import linprog

# reach and trunk from real poses (11/10, eval_coarse.py rows with a trustworthy body, A and B frames, image plane):
# hand contact from the shoulder centre 99th pct 1.57 arm, foot contact from the hip centre 99th pct 2.42,
# shoulder centre -> hip centre 5th-95th pct 0.69-1.36. Winter proportions gave 1.53 / 1.78 / 0.87 and rejected real moves.
R_HAND, R_FOOT = 1.60, 2.45
TRUNK_MIN, TRUNK = 0.65, 1.36
COM_D = 0.25                                    # COM depth off the wall (arm units ~ 12 cm)
REACH_X = 1.0                                   # calibration knob on both reaches
CAP, UNDER, MU_HOLD, MU_PALM, MU_WALL = 1.0, 0.5, 1.0, 0.7, 0.8
M_HAND, M_FOOT = 0.054, 0.036                   # 15 / 10 Nm in body weight x arm (60 kg, 0.475 m)
HOLD_D = COM_D                                  # a limb on a hold carries load out to HOLD_D off the wall (foot standing on
                                                # it, body hanging under a hand): moment about the wall axis up to
                                                # M + HOLD_D * f_z, so a hang or a stand under the COM is not rejected
PHIS = np.radians(np.arange(-75, 76, 15))
COM_T = 0.45                                    # COM between hip (0) and shoulder centre (COM_T of the trunk)
NDIR = 16
DIRS = np.c_[np.cos(np.arange(NDIR) * 2 * np.pi / NDIR), np.sin(np.arange(NDIR) * 2 * np.pi / NDIR)]


def reaches():
    return REACH_X * R_HAND / np.cos(np.pi / NDIR), REACH_X * R_FOOT / np.cos(np.pi / NDIR)    # circumscribed polygon


def stance(pts, kinds):
    """pts {limb: (x, y) arm units, image axes}, kinds {limb: 0 hold / 1 wall} -> (ok, why, s)."""
    L = sorted(pts); n = len(L)
    if n == 0: return False, "no contact", np.inf
    P = {l: np.array([pts[l][0], -pts[l][1]]) for l in L}                 # wall X, Z
    H = [l for l in L if kinds[l] == 0]
    RH, RF = reaches()
    # x = [hx, hz, tau, t, f(3n), M(3|H|), s]
    nf, nm = 3 * n, 3 * len(H); nx = 4 + nf + nm + 1; F, Mo, S = 4, 4 + nf, nx - 1
    best = (False, "unreachable", np.inf)
    for phi in PHIS:
        u = np.array([np.sin(phi), np.cos(phi)])                         # hip -> shoulder direction on the wall
        A, b, Aeq, beq = [], [], [], []
        def ub(c, r):
            row = np.zeros(nx)
            for i, v in c: row[i] += v
            A.append(row); b.append(r)
        for l in L:                                                      # reach: n.(p - centre) <= R
            for d in DIRS:
                if l < 2: ub([(0, -d[0]), (1, -d[1]), (2, -d @ u)], RH - d @ P[l])
                else: ub([(0, -d[0]), (1, -d[1])], RF - d @ P[l])
        ub([(3, 1), (2, -COM_T)], 0)                                     # t <= COM_T * tau
        def eq(c, r):
            row = np.zeros(nx)
            for i, v in c: row[i] += v
            Aeq.append(row); beq.append(r)
        fx = lambda k: F + 3 * k; fy = lambda k: F + 3 * k + 1; fz = lambda k: F + 3 * k + 2
        eq([(fx(k), 1) for k in range(n)], 0); eq([(fy(k), 1) for k in range(n)], 0); eq([(fz(k), 1) for k in range(n)], 1)
        # moments about the origin; contacts on the wall plane (y = 0), COM at (cx, -COM_D, cz), gravity -1 along z:
        # gravity moment = (COM_D, cx, 0), cx = hx + t * u_x
        eq([(fy(k), -P[l][1]) for k, l in enumerate(L)] + [(Mo + 3 * j, 1) for j in range(len(H))], -COM_D)
        eq([(fx(k), P[l][1]) for k, l in enumerate(L)] + [(fz(k), -P[l][0]) for k, l in enumerate(L)]
           + [(Mo + 3 * j + 1, 1) for j in range(len(H))] + [(0, 1), (3, u[0])], 0)
        eq([(fy(k), P[l][0]) for k, l in enumerate(L)] + [(Mo + 3 * j + 2, 1) for j in range(len(H))], 0)
        bounds = [(None, None), (None, None), (TRUNK_MIN, TRUNK), (0, None)] + [(None, None)] * nf
        bounds += [(-(M_HAND if l < 2 else M_FOOT), M_HAND if l < 2 else M_FOOT) for l in H for _ in range(3)] + [(0, None)]
        for k, l in enumerate(L):
            if kinds[l] == 1:                                            # wall: push only, friction
                mu = MU_PALM if l < 2 else MU_WALL
                ub([(fy(k), 1)], 0)
                for i in (fx(k), fz(k)): ub([(i, 1), (fy(k), mu)], 0); ub([(i, -1), (fy(k), mu)], 0)
            elif l < 2:                                                  # hand on a hold: load <= s * CAP
                for i in (fx(k), fy(k), fz(k)): ub([(i, 1), (S, -CAP)], 0)
                for i in (fx(k), fy(k)): ub([(i, -1), (S, -CAP)], 0)
                ub([(fz(k), -1), (S, -UNDER * CAP)], 0)
            else:                                                        # foot on a hold
                bounds[fz(k)] = (0, None)
                ub([(fx(k), 1), (fz(k), -MU_HOLD)], 0); ub([(fx(k), -1), (fz(k), -MU_HOLD)], 0); ub([(fy(k), 1), (fz(k), -MU_HOLD)], 0)
        for j, l in enumerate(H):                                        # hold lever: |M_x| <= M + HOLD_D * f_z
            mx, m0 = Mo + 3 * j, (M_HAND if l < 2 else M_FOOT); bounds[mx] = (None, None)
            ub([(mx, 1), (fz(L.index(l)), -HOLD_D)], m0); ub([(mx, -1), (fz(L.index(l)), -HOLD_D)], m0)
        c = np.zeros(nx); c[S] = 1
        r = linprog(c, A_ub=np.array(A), b_ub=np.array(b), A_eq=np.array(Aeq), b_eq=np.array(beq), bounds=bounds, method="highs")
        if r.status != 0: continue
        s = float(r.x[S])
        if s < best[2]: best = (s <= 1.0, "ok" if s <= 1.0 else "hand load over cap", s)
        if s <= 1e-9: break
    if best[1] == "unreachable" and reach_only(P, L): best = (False, "no balance", np.inf)
    return best


def reach_only(P, L):
    """Is reach alone satisfiable (to tell 'unreachable' from 'no balance')?"""
    RH, RF = reaches()
    for phi in PHIS:
        u = np.array([np.sin(phi), np.cos(phi)]); A, b = [], []
        for l in L:
            for d in DIRS:
                A.append([-d[0], -d[1], -(d @ u) if l < 2 else 0]); b.append((RH if l < 2 else RF) - d @ P[l])
        r = linprog(np.zeros(3), A_ub=np.array(A), b_ub=np.array(b), bounds=[(None, None), (None, None), (TRUNK_MIN, TRUNK)], method="highs")
        if r.status == 0: return True
    return False


def check(ea, ca, eb, cb, mv):
    """Move A -> B. ea/eb (4,2) arm units, ca/cb (4,) 0 hold 1 wall 2 air, mv (4,) bool -> (ok, why, effort)."""
    rest = {l: ea[l] for l in range(4) if not mv[l] and ca[l] < 2}
    eff = []
    if len(rest) >= 2:
        ok, why, s = stance(rest, {l: ca[l] for l in rest})
        if not ok: return False, "release: " + why, np.inf
        eff.append(s)
    pts = {l: (eb[l] if mv[l] else ea[l]) for l in range(4) if (cb[l] if mv[l] else ca[l]) < 2}
    kinds = {l: (cb[l] if mv[l] else ca[l]) for l in pts}
    ok, why, s = stance(pts, kinds)
    if not ok: return False, "B: " + why, np.inf
    return True, "ok", max(eff + [s])


EFFORT = dict(HOLD_D=0.05, COM_D=0.45)      # realistic limits for the efficiency score (the veto above is generous)


def effort(ea, ca, eb, cb, mv):
    """Hand load of the move (largest hand force per axis, body weights; max of release and B) under the realistic
    limits EFFORT: the body further off the wall and holds carrying load only close to the wall, so the hands must
    pull. With the veto's generous limits the LP stands on the feet and 96% of real moves get 0.
    inf = no balance under these limits (a hang, a dynamic move): treat as the hardest."""
    old = {k: globals()[k] for k in EFFORT}; globals().update(EFFORT)
    try: return check(ea, ca, eb, cb, mv)[2]
    finally: globals().update(old)


if __name__ == "__main__":
    # self-check: hanging on one jug with feet on holds below passes; feet only on the wall far above the hands fails;
    # one hand on the wall with no feet (palm on a vertical wall, pulling needed) fails; hands 4 arm apart unreachable.
    hold, wall = 0, 1
    ok, w, s = stance({0: (0, -1.5), 1: (0.4, -1.5), 2: (-0.3, 1.2), 3: (0.3, 1.2)}, {0: 0, 1: 0, 2: 0, 3: 0}); assert ok, w
    ok, w, s = stance({0: (0, -1.5), 2: (0.3, 1.0), 3: (-0.3, 1.0)}, {0: 1, 2: 0, 3: 0}); print("hand on wall + 2 feet on holds:", ok, w, round(s, 3))
    assert not stance({0: (0, -1.5)}, {0: 1})[0]
    assert stance({0: (-2.0, -1.0), 1: (2.0, -1.0)}, {0: 0, 1: 0})[1] in ("unreachable",)
    ok, w, s = stance({0: (0, -1.5)}, {0: 0}); print("one hand on a jug:", ok, w, round(s, 3))
    ea = np.array([[-0.3, -1.2], [0.3, -1.2], [-0.3, 1.6], [0.3, 1.6]]); eb = ea.copy(); eb[1] = (0.6, -2.0)
    z, m = np.zeros(4, int), np.array([0, 1, 0, 0], bool)
    assert check(ea, z, eb, z, m)[2] < 1e-6 < effort(ea, z, eb, z, m) < 1 and COM_D == 0.25      # effort > 0, globals restored
    print("self-check ok")
