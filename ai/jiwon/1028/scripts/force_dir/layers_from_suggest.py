"""단계 계수 페이지의 1차 판단(제안)과 기본 계수로, 페이지의 '결과 저장'과 같은 형식의 JSON 을 만든다 (브라우저 없이).
계산식은 outline_layers_template.html 의 calc() 와 같다.
  python scripts/force_dir/layers_from_suggest.py <단계계수 html> <출력 json> [--approved "메모"]"""
import argparse, datetime, json, math, re
import numpy as np

DIR = ["D", "DL", "L", "UL", "U", "UR", "R", "DR"]

def calc(h, C):
    q, b, rl = C["quality"][h["type"]], C["beta"][h["type"]], {int(k): v for k, v in h["suggest"].items()}
    w = [(C["role"]["used"] if k in rl else C["role"]["body"]) if rl else C["role"]["unknown"] for k in range(len(h["edges"]))]
    qe = [[max(q[0], C["hook"]["pull"]) if rl.get(k) == "h" else q[0] for k in range(len(h["edges"]))], [q[1]] * len(h["edges"])]
    rel = h["rel_area"] if h["rel_area"] is not None else C["size_ref"]
    size = min(1, math.sqrt(rel / C["size_ref"])); out = dict(size=size, q=q)
    t = np.arange(360)
    for mi, m in enumerate(["pull", "push"]):
        beta = b[mi]; geo = np.zeros(360); num = np.zeros(360); den = np.zeros(360)
        for k, e in enumerate(h["edges"]):
            d = (e["psi"] + 180 - t + 180) % 360 - 180
            v = np.where(np.abs(d) < beta, e["L"] * np.cos(np.pi / 2 * d / beta), 0)
            geo += v * w[k]; num += v * w[k] * qe[mi][k]; den += v
        mx = den.max() or 1
        b8 = lambda a: [float(np.mean(a[[(k * 45 + j) % 360 for j in range(-22, 23)]]) / mx) for k in range(8)]
        out[m + "Geo"] = b8(geo); out[m] = [v * size for v in b8(num)]; out[m + "G"] = [v * g for v, g in zip(out[m], C["gravity"][m])]
    return out, rl

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("html"); ap.add_argument("out"); ap.add_argument("--approved", default="")
    a = ap.parse_args()
    D = json.loads(re.search(r"const DATA = (\{.*?\});\n", open(a.html, encoding="utf-8").read(), re.S).group(1)); C = D["coef"]
    r3 = lambda v: round(v, 3); o = lambda arr: {d: r3(v) for d, v in zip(DIR, arr)}
    holds = []
    for h in D["holds"]:
        r, rl = calc(h, C)
        img = lambda p: [round(p[0] / h["scale"] + h["crop"][0], 1), round(p[1] / h["scale"] + h["crop"][1], 1)]
        holds.append(dict(id=h["id"], hold_type=h["type"], rel_area=h["rel_area"], size=r3(r["size"]), quality=r["q"], reviewed=bool(a.approved), edited_by_human=False,
                          suggested_edges=h["suggest"], suggest_why=h["suggest_why"],
                          used_edges=[dict(edge=k, kind="걸림면" if rl[k] == "h" else "마찰면", image=[img(h["edges"][k]["a"]), img(h["edges"][k]["b"])]) for k in sorted(rl)],
                          geo_role8_pull=o(r["pullGeo"]), geo_role8_push=o(r["pushGeo"]), pull8=o(r["pull"]), push8=o(r["push"]),
                          pull8_gravity=o(r["pullG"]), push8_gravity=o(r["pushG"]), memo=a.approved))
    out = dict(problem=D["problem"], image=D["image"], source=D["source"], excluded=D["excluded"], method=D["method"], angle=D["angle"],
               saved_at=datetime.datetime.now().isoformat(timespec="seconds"),
               formula="능력 = ①기하 × ②면역할 × (③면품질, 걸림면 pull 은 max(③, ⑥걸림)) × ④크기, 중력반영 = 능력 × ⑤중력", coef=C, coef_default=C, holds=holds)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("wrote", a.out, len(holds), "holds")

if __name__ == "__main__":
    main()
