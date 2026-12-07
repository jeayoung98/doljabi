"""What the climber looks like: a wooden-mannequin skin over the physics capsules, and its colour modes.

The skin is display only (geom group 1, no mass, no collision). The capsules that the grader uses for mass and
collisions sit in group 3, which renderers hide by default. Shapes are convex hulls of a few cross-section rings
(tapered limbs, blocky torso / pelvis / head) plus balls at the joints; sizes are fractions of body height taken
from a ~7.5-head artist's mannequin (head 13% of height, shoulders ~2 head widths, thick thighs, ball knees).

Geom names: sk_<part>_<s|j><n>   part = T (head, torso, pelvis), LA, RA, LL, RL;  s = surface, j = joint ball.
"""
import numpy as np

PARTS = {"T": "몸통", "LA": "왼팔", "RA": "오른팔", "LL": "왼다리", "RL": "오른다리"}
LIMB_RGB = {"LA": (0.18, 0.50, 0.93), "RA": (0.92, 0.34, 0.34), "LL": (0.15, 0.68, 0.38), "RL": (0.61, 0.32, 0.88),
            "T": (0.98, 0.72, 0.20)}
# look -> (surface rgba, joint rgba)
LOOKS = {"gray": ((0.80, 0.82, 0.86, 0.66), (0.56, 0.59, 0.65, 0.82)),      # light grey, see-through
         "white": ((1.0, 1.0, 1.0, 1.0), (0.80, 0.82, 0.85, 1.0)),          # plain white, solid
         "limbs": ((0.86, 0.87, 0.89, 1.0), (0.62, 0.64, 0.68, 1.0))}       # arms / legs in their own colours
DIM = ((0.84, 0.86, 0.89, 0.30), (0.60, 0.63, 0.68, 0.40))                  # the rest, when parts are highlighted


def ring(z, rx, ry, n=24, p=2.0, cx=0.0, cy=0.0):
    """n points of a superellipse (p = 2 round, larger = boxier) at height z."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    return np.c_[cx + rx * np.sign(c) * np.abs(c) ** (2 / p), cy + ry * np.sign(s) * np.abs(s) ** (2 / p), np.full(n, z)]


class Skin:
    """Collects mesh assets and geoms as MJCF text."""

    def __init__(self):
        self.assets, self.n = [], 0

    def hull(self, part, pts, kind="s"):
        self.n += 1
        name = f"skm{self.n}"
        self.assets.append(f'<mesh name="{name}" vertex="{" ".join(f"{v:.4f}" for v in np.asarray(pts).ravel())}"/>')
        return self.geom(part, kind, f'type="mesh" mesh="{name}"')

    def ball(self, part, pos, r):
        return self.geom(part, "j", f'type="sphere" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" size="{r:.4f}"')

    def geom(self, part, kind, shape):
        self.n += 1
        rgba = LOOKS["gray"][kind == "j"]
        return (f'<geom name="sk_{part}_{kind}{self.n}" {shape} group="1" contype="0" conaffinity="0" density="0" '
                f'rgba="{" ".join(map(str, rgba))}"/>')


def build(H, sw, hw, torso, ua, fa, hand, th, sh, ankle_h, foot):
    """Skin geoms per body (dict body name -> MJCF text) and the mesh assets. Lengths in m, as in body.build_xml."""
    k, out = Skin(), {}
    T = torso
    # head: narrow crown, wide at the brow, tapering to the chin; neck; chest wide at the shoulders, narrow waist
    head = np.r_[ring(T + 0.182 * H, 0.028 * H, 0.034 * H, p=2.6), ring(T + 0.166 * H, 0.043 * H, 0.050 * H, p=2.8),
                 ring(T + 0.122 * H, 0.047 * H, 0.055 * H, p=3), ring(T + 0.078 * H, 0.038 * H, 0.046 * H, p=3),
                 ring(T + 0.052 * H, 0.022 * H, 0.028 * H, p=2.6, cy=0.008 * H)]
    chest = np.r_[ring(T + 0.014 * H, 0.100 * H, 0.048 * H, p=2.6), ring(T - 0.028 * H, 0.118 * H, 0.062 * H, p=2.8),
                  ring(T - 0.100 * H, 0.108 * H, 0.066 * H, p=2.8), ring(T - 0.158 * H, 0.090 * H, 0.056 * H, p=2.6)]
    belly = np.r_[ring(T - 0.150 * H, 0.076 * H, 0.050 * H, p=2.6), ring(0.055 * H, 0.072 * H, 0.048 * H, p=2.6)]
    out["torso"] = "\n        ".join([
        k.hull("T", head), k.hull("T", chest), k.hull("T", belly),
        k.geom("T", "j", f'type="cylinder" fromto="0 0 {T - 0.01 * H:.4f} 0 0 {T + 0.07 * H:.4f}" size="{0.033 * H:.4f}"')])
    hips = np.r_[ring(0.072 * H, 0.094 * H, 0.054 * H, p=3), ring(0.030 * H, 0.128 * H, 0.066 * H, p=3),
                 ring(-0.030 * H, 0.112 * H, 0.062 * H, p=3), ring(-0.088 * H, 0.030 * H, 0.042 * H, p=2.4)]
    out["pelvis"] = k.hull("T", hips)
    for s, side in ((-1, "L"), (1, "R")):
        A, L = side + "A", side + "L"
        upper = np.r_[ring(-0.020 * H, 0.033 * H, 0.035 * H), ring(-0.45 * ua, 0.032 * H, 0.034 * H),
                      ring(-ua + 0.012 * H, 0.025 * H, 0.026 * H)]
        cap = np.r_[ring(0.030 * H, 0.022 * H, 0.026 * H, cx=-s * 0.010 * H), ring(0.004 * H, 0.040 * H, 0.042 * H),
                    ring(-0.040 * H, 0.036 * H, 0.038 * H)]                    # rounded shoulder cap
        out[side + "_uarm"] = k.hull(A, cap) + k.hull(A, upper)
        fore = np.r_[ring(-0.012 * H, 0.026 * H, 0.027 * H), ring(-0.32 * fa, 0.028 * H, 0.029 * H),
                     ring(-fa + 0.010 * H, 0.017 * H, 0.019 * H)]
        out[side + "_farm"] = k.ball(A, (0, 0, 0), 0.026 * H) + k.hull(A, fore)
        mitt = np.r_[ring(-0.006 * H, 0.011 * H, 0.019 * H, p=3), ring(-0.42 * hand, 0.013 * H, 0.040 * H, p=3),
                     ring(-0.96 * hand, 0.008 * H, 0.026 * H, p=3)]            # flat: thin in x, palm faces the body
        out[side + "_hand"] = k.ball(A, (0, 0, 0), 0.018 * H) + k.hull(A, mitt)
        thigh = np.r_[ring(-0.012 * H, 0.056 * H, 0.060 * H), ring(-0.40 * th, 0.053 * H, 0.057 * H),
                      ring(-th + 0.016 * H, 0.038 * H, 0.040 * H)]
        out[side + "_thigh"] = k.hull(L, thigh)                               # the hip joint is inside the pelvis block
        shin = np.r_[ring(-0.020 * H, 0.032 * H, 0.033 * H), ring(-0.30 * sh, 0.035 * H, 0.038 * H, cy=-0.006 * H),
                     ring(-sh + 0.014 * H, 0.020 * H, 0.022 * H)]
        out[side + "_shank"] = k.ball(L, (0, 0, 0), 0.035 * H) + k.hull(L, shin)
        zs = -ankle_h - 0.020 * H                                              # sole, as low as the foot capsule
        wedge = [(x * H * w, y * foot, z) for w in (-1, 1) for x, y, z in (
            (0.027, -0.25, zs), (0.040, 0.45, zs), (0.030, 0.78, zs),          # sole: heel, ball, toe
            (0.023, -0.20, zs + 0.050 * H), (0.026, 0.06, -0.004 * H), (0.028, 0.76, zs + 0.020 * H))]
        out[side + "_foot"] = k.ball(L, (0, 0, 0), 0.021 * H) + k.hull(L, wedge)
    return out, "\n    ".join(k.assets)


def apply_look(m, look="gray", highlight=()):
    """Colour the skin geoms of a compiled model. look: gray / white / limbs. highlight: parts (LA, RA, LL, RL, T)
    shown in their own colour while the rest is dimmed; with highlight the look only sets the base."""
    import mujoco
    if look not in LOOKS:
        raise SystemExit(f"look {look!r}: use one of {', '.join(LOOKS)}")
    bad = set(highlight) - set(PARTS)
    if bad:
        raise SystemExit(f"highlight {sorted(bad)}: use {', '.join(PARTS)}")
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        i = name.find("sk_")
        if i < 0:
            continue
        part, kind = name[i:].split("_")[1], name[i:].split("_")[2][0]
        base = (DIM if highlight else LOOKS[look])[kind == "j"]
        coloured = part in highlight or (look == "limbs" and not highlight and part != "T")
        m.geom_rgba[g] = (*LIMB_RGB[part], 1.0) if coloured and kind == "s" else base
