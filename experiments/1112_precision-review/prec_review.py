"""Precision of the candidate list by a person's judgement (11/11): of what we list, how much is usable?

Recall (real move in the list) is all we measured; adding candidates only ever raised it. Precision needs a judgement
per candidate, because the labels hold one real move per stance and every other candidate would count as wrong.
Judged: "possible and sensible", not "the best move" (that is efficiency, a separate question):
  ok   usable : the limb reaches the spot without jumping, the body can stay on the wall after it, and the move goes
                up or sets up the next one (for a wall option: a foot can be put there)
  meh  unsure : reachable and holdable but awkward, or it depends on the hold's shape
  no          : out of reach, or the body cannot stay on
Cards (blind: no rank, no source shown; order shuffled inside a stance), ROWS random test v2 rows with a trusted pose:
  the first 3 picks in efficiency order | 2 random other candidates of the list | 2 random foot wall options |
  the real move as a hidden control (when it is not already one of the picked cards): it should nearly always be "ok".
Card = the frame of stance A (white = pose now, coloured rings = limb ends now), yellow arrow = the limb that moves and
where to (ring = hold, square = wall, X = air), red = the body the pose MLP predicts after the move.

All steps from run/, X = PYTHONPATH=$R/src python $R/experiments/1112_precision-review/prec_review.py (R = <repo>; needs PIL, no torch)
Step 1  $X cards
          -> run/tf_misses/prec_review/cards/<n>.jpg, cards.json (what each card is; not shown on the page)
Step 2  ... prec_review.py page    -> run/tf_misses/prec_review.html (served by the "tf-misses" preview, port 8771);
          choices stay in the browser (localStorage "prec_review"); 내보내기 gives them as JSON
Step 3  ... prec_review.py score <labels.json>   -> run/prec_review.txt
Input (in run/): what knn.load reads, out/viz frames, tf_misses/cands.pkl, eff_rank.pkl, cand_pose.pkl (cand_pose.py),
  tf_misses/cands_wall.pkl + cands_wall_pose.pkl (cands_wall.py).
Second review on the realistic hold condition (route_cands.py): SRC=route TAG=_route in front of every step. It reads
the candidate files under run/route/, takes the stances of the first review (same 25, so the two can be compared), and
writes run/tf_misses/prec_review_route/, prec_review_route.html (localStorage "prec_review_route"), prec_review_route.txt.
ponytail: one judge; a second judge on a subset if the numbers are going to be quoted.
"""
import os, sys, csv, json, pickle, pathlib, numpy as np, knn

SRC, TAG = pathlib.Path(os.environ.get("SRC", ".")), os.environ.get("TAG", "")     # SRC=route TAG=_route: the realistic hold condition
OUT = pathlib.Path("tf_misses/prec_review" + TAG); ROWS, LIMB, KIND = 25, ["왼손", "오른손", "왼발", "오른발"], ["홀드", "벽", "허공"]
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (9, 23), (10, 24), (15, 17), (16, 20)]
RECALL = {"list": 0.762, "list + wall": 0.793}          # run/cands_wall.txt (radius 0.3), test v2 575 rows
if (SRC / "recall.json").exists(): RECALL = json.load(open(SRC / "recall.json"))     # route_cands.py
# cards() copies RECALL to OUT/recall.json and score() reads it there: the precision of a card set goes with the recall of
# the list its cards were drawn from, also after the list is rebuilt (11/12: "one candidate a hold" changed the lists).


def cards():
    from PIL import Image, ImageDraw, ImageFont
    D = knn.load(); d = np.load("moves.npz"); ok = np.where(knn.ok_rows(d))[0]; m = list(csv.DictReader(open("moves.csv", encoding="utf-8")))
    CA = pickle.load(open(SRC / "tf_misses/cands.pkl", "rb")); CP = pickle.load(open(SRC / "cand_pose.pkl", "rb"))
    CW = pickle.load(open(SRC / "tf_misses/cands_wall.pkl", "rb")); PW = pickle.load(open(SRC / "tf_misses/cands_wall_pose.pkl", "rb"))
    fr = lambda i: pathlib.Path("out/viz") / f"{m[ok[i]]['video_id']}_{m[ok[i]]['from_frame']}.jpg"
    rng = np.random.default_rng(0); (OUT / "cards").mkdir(parents=True, exist_ok=True); font = ImageFont.truetype("malgun.ttf", 22)
    pool = [i for i in CP["rows"] if len(CP["order"][i]) >= 3 and len(CW.get(int(i), [])) >= 2 and int(i) in PW and fr(i).exists()]
    rows = rng.choice(pool, min(ROWS, len(pool)), replace=False); meta = []
    if TAG:                                              # the stances of the first review, in its order
        first = json.load(open("tf_misses/prec_review/cards.json", encoding="utf-8")); rows = list(dict.fromkeys(c["row"] for c in first))
        pool = [i for i in rows if len(CP["order"][i]) >= 1 and fr(i).exists()]; print("stances of the first review kept:", len(pool), "of", len(rows)); rows = pool

    def draw(i, mv, eb, cb, pose):
        k = ok[i]; im = Image.open(fr(i)).convert("RGB"); H = int(np.load(f"out/{m[k]['video_id']}.npz")["hw"][0])
        im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS); sc = im.height / H
        arm, com = float(d["arm_px"][k]) * sc, d["com_a_px"][k] * sc; px = lambda p: tuple((np.asarray(p) * arm + com).tolist()); dr = ImageDraw.Draw(im)
        for a, b in EDGES: dr.line([px(pose[a]), px(pose[b])], fill=(255, 40, 40), width=4)
        for l in np.where(mv)[0]:
            s, t = np.array(px(D["ea"][i][l])), np.array(px(eb[l])); u = (t - s) / (np.linalg.norm(t - s) + 1e-6) * 22; q = np.array([-u[1], u[0]]) * 0.6
            dr.line([tuple(s), tuple(t)], fill=(255, 230, 0), width=5); dr.polygon([tuple(t), tuple(t - u + q), tuple(t - u - q)], fill=(255, 230, 0))
            box = [t[0] - 20, t[1] - 20, t[0] + 20, t[1] + 20]
            if cb[l] == 0: dr.ellipse(box, outline=(255, 230, 0), width=5)
            elif cb[l] == 1: dr.rectangle(box, outline=(255, 230, 0), width=5)
            else: dr.line(box, fill=(255, 230, 0), width=5); dr.line([box[0], box[3], box[2], box[1]], fill=(255, 230, 0), width=5)
        c = np.array(px(np.nanmean(np.concatenate([D["ea"][i], eb[mv]]), 0))); R = 3.0 * arm
        im = im.crop((int(max(0, c[0] - R)), int(max(0, c[1] - R * 1.15)), int(min(im.width, c[0] + R)), int(min(im.height, c[1] + R * 1.15)))); im.thumbnail((440, 520))
        dr = ImageDraw.Draw(im); txt = ", ".join(f"{LIMB[l]} → {KIND[min(int(cb[l]), 2)]}" for l in np.where(mv)[0])
        dr.text((8, 6), txt, fill=(255, 255, 0), font=font, stroke_width=3, stroke_fill=(0, 0, 0)); return im, txt

    for g, i in enumerate(rows):
        ea, ca = D["ea"][i], D["ca"][i]; order = CP["order"][i]; items = [(f"top{n + 1}", k) for n, k in enumerate(order[:3])]
        rest = order[3:]; items += [("other", int(k)) for k in rng.choice(rest, min(2, len(rest)), replace=False)] if rest else []
        nw = len(CW.get(int(i), [])) if int(i) in PW else 0
        items += [("wall", int(j)) for j in rng.choice(nw, min(2, nw), replace=False)]
        same = lambda c: (c[0] == D["mv"][i]).all() and (np.linalg.norm(c[1][c[0]] - D["eb"][i][c[0]], axis=1) < knn.HIT).all()
        isreal = [kind != "wall" and bool(same(CA[i][k])) for kind, k in items]
        if not any(isreal): items.append(("real", -1)); isreal.append(True)
        for o in rng.permutation(len(items)):
            kind, k = items[o]
            if kind == "real": mv, eb, cb, pose = D["mv"][i], D["eb"][i], D["cb"][i], CP["real"][i]
            elif kind == "wall": (mv, eb, cb), pose = CW[int(i)][k], PW[int(i)][k]
            else: mv, tgt, ct = CA[i][k]; eb, cb, pose = np.where(mv[:, None], tgt, ea), np.where(mv, ct, ca), CP["pose"][i][k]
            im, txt = draw(i, mv, eb, cb, pose); n = len(meta); im.save(OUT / "cards" / f"{n}.jpg", quality=85)
            meta.append(dict(n=n, group=g, row=int(i), vid=str(D["vid"][i]), kind=kind, k=int(k), real=bool(isreal[o]), text=txt,
                             n_list=len(order), n_wall=len(CW.get(int(i), []))))
    json.dump(meta, open(OUT / "cards.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    json.dump({k: RECALL[k] for k in ("list", "list + wall")}, open(OUT / "recall.json", "w"))
    cnt = {k: sum(c["kind"] == k for c in meta) for k in ("top1", "top2", "top3", "other", "wall", "real")}
    print(f"{len(meta)} cards, {len(rows)} stances (pool {len(pool)}): {cnt}; cards that are the real move {sum(c['real'] for c in meta)}")


def page():
    C = json.load(open(OUT / "cards.json", encoding="utf-8")); KO = {"ok": "쓸 만함", "meh": "애매", "no": "아님"}; G = {}
    for c in C: G.setdefault(c["group"], []).append(c)
    card = lambda c: (f'<div class=card data-n={c["n"]}><img loading=lazy src="prec_review{TAG}/cards/{c["n"]}.jpg"><div class=r>'
                      + "".join(f'<label class={k}><input type=radio name=c{c["n"]} value={k}> {t}</label>' for k, t in KO.items()) + "</div></div>")
    body = "".join(f"<h3>자세 {g + 1} / {len(G)}</h3><div class=row>{''.join(card(c) for c in cs)}</div>" for g, cs in G.items())
    html = ("<!doctype html><meta charset=utf-8><title>후보 정밀도 표시</title><style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px;max-width:1900px}"
            ".row{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:26px}.card{border:2px solid #444;padding:5px;width:300px}.card.done{border-color:#2a6}"
            ".card img{width:100%;display:block}.r{display:flex;gap:4px;margin-top:5px}.r label{flex:1;text-align:center;padding:7px 0;border:1px solid #555;border-radius:4px;cursor:pointer;font-size:14px}"
            ".r input{display:none}.r label:has(input:checked).ok{background:#1d7a3a}.r label:has(input:checked).meh{background:#8a6a00}.r label:has(input:checked).no{background:#9a2222}"
            "#bar{position:sticky;top:0;background:#111;padding:8px 0;z-index:2;border-bottom:1px solid #333}button{font-size:15px;padding:6px 12px}textarea{width:100%;height:70px}"
            "li{margin:3px 0}</style>"
            f"<h2>후보 정밀도 표시{' (문제의 홀드를 전부 아는 조건)' if TAG else ''} — 카드 {len(C)}개, 자세 {len(G)}개</h2>"
            "<p>카드 하나 = 후보 동작 하나입니다. <b>가능하고 말이 되는 동작인가</b>만 봅니다. 가장 좋은 동작인지는 보지 않습니다.</p><ul>"
            "<li><b>그림:</b> 흰 선 = 지금 자세, 노란 화살표 = 옮기는 손발과 도착점(동그라미 = 홀드, 네모 = 벽, X = 허공), 빨간 선 = 옮긴 뒤의 예상 자세</li>"
            "<li><b>쓸 만함:</b> ① 뛰지 않고 닿는다 ② 옮긴 뒤 벽에 붙어 있을 수 있다 ③ 올라가거나 다음 동작을 준비하는 움직임이다 (벽: 거기에 발을 디딜 수 있다)</li>"
            "<li><b>애매:</b> 닿고 버티지만 어색하거나, 홀드 모양을 알아야 판단된다</li><li><b>아님:</b> 닿지 않거나 버틸 수 없다</li>"
            "<li>같은 자세의 카드는 무작위 순서입니다. 고른 값은 이 브라우저에 저장됩니다. 다 고르면 <b>내보내기</b>를 눌러 나온 글자를 전부 복사해 주세요.</li></ul>"
            "<div id=bar><button onclick=\"exp()\">내보내기</button> <span id=cnt></span><textarea id=out readonly placeholder='내보내기를 누르면 여기에 결과가 나옵니다'></textarea></div>"
            f"{body}"
            f"<script>const K='prec_review{TAG}';" "function get(){const o={};document.querySelectorAll('.card').forEach(c=>{const e=c.querySelector('input:checked');if(e)o[c.dataset.n]=e.value});return o}"
            "function show(){const o=get();document.querySelectorAll('.card').forEach(c=>c.classList.toggle('done',c.dataset.n in o));"
            "cnt.textContent='표시 '+Object.keys(o).length+' / '+document.querySelectorAll('.card').length}"
            "function exp(){out.value=JSON.stringify(get());out.select()}"
            "try{const s=JSON.parse(localStorage.getItem(K)||'{}');for(const n in s){const e=document.querySelector(`input[name=c${n}][value=${s[n]}]`);if(e)e.checked=true}}catch(e){}"
            "document.addEventListener('change',()=>{try{localStorage.setItem(K,JSON.stringify(get()))}catch(e){};show()});show()</script>")
    pathlib.Path(f"tf_misses/prec_review{TAG}.html").write_text(html, encoding="utf-8"); print(len(C), "cards,", len(G), f"stances -> tf_misses/prec_review{TAG}.html")


def rate(v, lenient):
    """Usable share of labels v and a rough 95% half-width (normal approximation)."""
    if not v: return np.nan, np.nan
    p = np.mean([x == "ok" or (lenient and x == "meh") for x in v]); return p, 1.96 * np.sqrt(p * (1 - p) / len(v))


def score(path):
    C = json.load(open(OUT / "cards.json", encoding="utf-8")); L = json.load(open(path, encoding="utf-8")); out = []
    RECALL = json.load(open(OUT / "recall.json")) if (OUT / "recall.json").exists() else globals()["RECALL"]
    C = [dict(c, v=L[str(c["n"])]) for c in C if str(c["n"]) in L]; G = {}
    for c in C: G.setdefault(c["group"], []).append(c)
    f1 = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
    out.append(f"{len(C)} cards judged, {len(G)} stances; labels {dict((k, sum(c['v'] == k for c in C)) for k in ('ok', 'meh', 'no'))}")
    for name, len_ in (("strict (usable only)", False), ("lenient (usable + unsure)", True)):
        use = lambda c: c["v"] == "ok" or (len_ and c["v"] == "meh"); out.append(f"\n{name}")
        for lab, sel in (("hidden control: the real move", lambda c: c["real"]), ("first pick", lambda c: c["kind"] == "top1"), ("first 3 picks", lambda c: c["kind"].startswith("top")),
                         ("other candidates of the list", lambda c: c["kind"] == "other"), ("foot wall options", lambda c: c["kind"] == "wall")):
            p, h = rate([c["v"] for c in C if sel(c)], len_); out.append(f"  {lab:32s} {p:.2f} +- {h:.2f}  ({sum(sel(c) for c in C)} cards)")
        g3 = [any(use(c) for c in cs if c["kind"].startswith("top")) for cs in G.values() if any(c["kind"].startswith("top") for c in cs)]
        out.append(f"  {'a usable move in the first 3':32s} {np.mean(g3):.2f}  ({len(g3)} stances)")
        num = den = 0.0                                   # whole list: the first 3 are all judged, the rest is a sample scaled up to its size
        for cs in G.values():
            top = [use(c) for c in cs if c["kind"].startswith("top")]; oth = [use(c) for c in cs if c["kind"] == "other"]; n = cs[0]["n_list"]
            num += sum(top) + (np.mean(oth) * (n - len(top)) if oth else 0); den += len(top) + (n - len(top) if oth else 0)
        pl = num / den; pw, _ = rate([c["v"] for c in C if c["kind"] == "wall"], len_); nl = np.mean([cs[0]["n_list"] for cs in G.values()]); nw = np.mean([cs[0]["n_wall"] for cs in G.values()])
        pc = (pl * nl + pw * nw) / (nl + nw)
        out.append(f"  precision of the list (entries, {nl:.1f} a stance): {pl:.2f}; with the wall options ({nl + nw:.1f} a stance): {pc:.2f}")
        out.append(f"  F1 with the recall of the real move (another yardstick than the judgement): list {f1(pl, RECALL['list']):.2f} (recall {RECALL['list']:.3f}), "
                   f"list + wall {f1(pc, RECALL['list + wall']):.2f} (recall {RECALL['list + wall']:.3f})")
    txt = "\n".join(out); print(txt); open(f"prec_review{TAG}.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    assert rate(["ok", "no", "meh", "ok"], False)[0] == 0.5 and rate(["ok", "no", "meh", "ok"], True)[0] == 0.75
    {"cards": cards, "page": page, "score": lambda: score(sys.argv[2])}[sys.argv[1]]()
