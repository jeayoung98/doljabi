"""Side-by-side viewer of the efficiency ranking (11/10): what the person did | the transformer's first pick | the
first pick of the efficiency order (eff_rank.py: least hand load per arm gained toward the top).
Rows = test v2 rows where the two picks differ: the LONG rows whose efficiency pick moves a limb the farthest (the
risk: long reaches the effort model may under-rate) + N_EVEN more spread evenly over the rest.
Yellow cross = the top (highest hold point touched in the attempt). Uses run/eff_rank.pkl and run/tf_misses/cands.pkl.
Arrival mark = contact type: ring = hold, square = wall (smear / palm), X = air (limb off the wall; not
necessarily a flag, the labels only record 'in the air'). A hold arrival with no known
hold point within knn.SNAP is drawn as a dashed-looking double ring and named "홀드 없는 곳" (the model said hold, but
no touched hold is there: maybe another problem's hold or bare wall).
Rows without a video frame get the pose skeleton (A joints; B joints on the real panel) drawn on the empty wall photo.
Writes run/tf_misses/eff_pairs.html (images embedded; served by the "tf-misses" preview, port 8771).
Usage (from run/, R = <repo>): PYTHONPATH=$R/src python $R/experiments/1110_candidate-review/eff_pairs.py
"""
import sys, csv, io, base64, pickle, pathlib, numpy as np, knn
from PIL import Image, ImageDraw
sys.argv = sys.argv[:1]
import eff_rank as E
from tf_pairs import frame, arrow, LIMB

LONG, N_EVEN = 30, 30
D = E.D; d = np.load("moves.npz"); ok = np.where(knn.ok_rows(d))[0]
CSV = list(csv.DictReader(open("moves.csv", encoding="utf-8")))
CA = pickle.load(open("tf_misses/cands.pkl", "rb")); P = pickle.load(open("eff_rank.pkl", "rb"))


def reach(i, c):
    return float(max(np.linalg.norm(c[1][l] - D["ea"][i][l]) for l in np.where(c[0])[0]))


def same(a, b):
    return (a[0] == b[0]).all() and (np.linalg.norm(a[1][a[0]] - b[1][a[0]], axis=1) < knn.HIT).all()


rows = []                                   # (i, real stats, transformer's first entry, efficiency first entry, candidate stats)
for i, (_, real, c) in zip(P["rows"], P["res"]):
    gt, ge = E.entries(CA[i], c, False), E.entries(CA[i], c)
    if gt and ge and not same(CA[i][gt[0]["rep"]], CA[i][ge[0]["rep"]]): rows.append((i, real, gt[0], ge[0], c))
rows.sort(key=lambda t: -reach(t[0], CA[t[0]][t[3]["rep"]]))
rest = rows[LONG:]; show = rows[:LONG] + rest[:: max(1, len(rest) // N_EVEN)][:N_EVEN]


def stat(x):
    e = "힘 값 없음" if not np.isfinite(x["effort"]) else f"힘 {x['effort']:.2f}"
    cst = "" if not np.isfinite(E.cost(x)) else f", 1 arm당 {E.cost(x):.2f}"
    return f"나아감 {x['progress']:.2f} arm, {e}{cst}"


CT = ["홀드", "벽 딛기/짚기", "허공"]          # the label only says "in the air"; it does not say flag
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
JA, JB = d["A"][ok], d["B"][ok]


def off_hold(i, p):
    return not len(D["holds"][i]) or np.linalg.norm(D["holds"][i] - p, axis=1).min() >= knn.SNAP


def kind(i, l, p, ct):
    return "홀드 없는 곳" if ct == 0 and off_hold(i, p) else CT[ct]


def limbs(i, mv, tgt, ct): return ", ".join(f"{LIMB[m]} → {kind(i, m, tgt[m], int(ct[m]))}" for m in np.where(mv)[0])


def entry(i, g):
    """(mv, tgt, ct) drawn for an entry = its representative's landing limbs + the attached flags; and its caption."""
    mv, tgt, ct = (x.copy() for x in CA[i][g["rep"]]); mv &= ct < 2
    cap = limbs(i, mv, tgt, ct) if mv.any() else ""
    for l, p in g["flags"]: mv[l] = True; tgt[l] = p; ct[l] = 2
    ff = E.entry_flags(i, CA[i], g)                                      # flag = one foot off while a hand lands (knn.flag_feet)
    fl = ", ".join(f"{LIMB[l]} {'플래깅' if l in ff else '허공'}" for l, _ in g["flags"])
    return (mv, tgt, ct), (cap + (" · 함께: " if cap else "") + fl if fl else cap)


def mark(dr, i, m, b, ct, col):
    x, y = b
    if ct == 1: dr.rectangle([x - 16, y - 16, x + 16, y + 16], outline=col, width=5)
    elif ct == 2: dr.line([x - 16, y - 16, x + 16, y + 16], fill=col, width=6); dr.line([x - 16, y + 16, x + 16, y - 16], fill=col, width=6)
    else:
        dr.ellipse([x - 18, y - 18, x + 18, y + 18], outline=col, width=5)
        if off_hold(i, m): dr.ellipse([x - 28, y - 28, x + 28, y + 28], outline=(255, 255, 255), width=2)


def skeleton(dr, J, px):
    for a, b in BONES:
        if J[a, 2] > 0.3 and J[b, 2] > 0.3: dr.line([px(J[a, :2]), px(J[b, :2])], fill=(255, 255, 255), width=4)
    if J[0, 2] > 0.3: x, y = px(J[0, :2]); dr.ellipse([x - 12, y - 12, x + 12, y + 12], outline=(255, 255, 255), width=4)


cards = []
for n, (i, real, gt, ge, c) in enumerate(show):
    k = ok[i]; r = CSV[k]; panels = []; kt, ke = gt["rep"], ge["rep"]; (ct_, capt), (ce_, cape) = entry(i, gt), entry(i, ge)
    specs = [("실제", r["to_frame"], (D["mv"][i], D["eb"][i], D["cb"][i]), (0, 255, 80), f"실제: {limbs(i, D['mv'][i], D['eb'][i], D['cb'][i])} · {stat(real)}"),
             ("tf", r["from_frame"], ct_, (255, 60, 60), f"트랜스포머 1위: {capt} · {stat(c[kt])}"),
             ("eff", r["from_frame"], ce_, (60, 160, 255), f"효율 1위: {cape} · {stat(c[ke])}")]
    for side, f, (mv, tgt, ct), col, title in specs:
        im, sc, has = frame(r, f)
        arm, com = float(d["arm_px"][k]) * sc, d["com_a_px"][k] * sc; px = lambda p: tuple((np.asarray(p) * arm + com).tolist())
        dr = ImageDraw.Draw(im)
        for h in D["holds"][i]: x, y = px(h); dr.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(255, 255, 255), width=2)
        t = E.top_of(i)
        if t is not None: x, y = px(t); dr.line([x - 14, y, x + 14, y], fill=(255, 230, 0), width=5); dr.line([x, y - 14, x, y + 14], fill=(255, 230, 0), width=5)
        if not has: skeleton(dr, (JB if side == "실제" else JA)[i], px)
        for m in np.where(mv)[0]:
            a, b = px(D["ea"][i][m]), px(tgt[m]); arrow(dr, a, b, col); mark(dr, i, tgt[m], b, int(ct[m]), col)
        cx, cy = px(D["ea"][i].mean(0)); R = 3.2 * arm
        im = im.crop((int(max(0, cx - R)), int(max(0, cy - R * 1.25)), int(min(im.width, cx + R)), int(min(im.height, cy + R * 1.25))))
        im.thumbnail((400, 540)); b = io.BytesIO(); im.save(b, "JPEG", quality=78); panels.append((title, base64.b64encode(b.getvalue()).decode()))
    tag = "멀리 뻗는 추천" if n < LONG else "고르게 뽑음"
    cards.append(f'<div class=card><h3>#{n} {r["row_id"]} · {tag} · 효율 추천 이동 {reach(i, CA[i][ke]):.2f} arm</h3><div class=row>'
                 + "".join(f'<figure><figcaption>{t}</figcaption><img src="data:image/jpeg;base64,{s}"></figure>' for t, s in panels) + "</div></div>")
html = ("<!doctype html><meta charset=utf-8><title>효율 추천 비교</title><style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px}"
        ".row{display:flex;gap:8px}figure{margin:0;flex:1;min-width:0}figcaption{font-size:13px;margin:4px 0}img{max-width:400px;width:100%}"
        ".card{border-bottom:1px solid #444;padding:12px 0}h3{margin:4px 0;font-size:16px}</style>"
        f"<h2>효율 추천 비교 {len(show)}개 (test v2, 두 추천이 다른 {len(rows)}행 중)</h2>"
        "<p>왼쪽 = 사람이 실제로 한 동작(도착 프레임, 초록). 가운데 = 트랜스포머 1위(출발 프레임, 빨강). 오른쪽 = 효율 1위(출발 프레임, 파랑). "
        "허공으로 가는 손발은 따로 된 추천이 아니라 손 동작에 딸린 것으로 표시함. 그중 '손 하나가 옮겨 가는 동안 한 발만 떼고 다른 발은 그대로 딛고 있는' 경우를 플래깅이라고 적음(글에서 '함께: 왼발 플래깅'). 그 밖은 '허공'. "
        "도착 표시: 동그라미 = 홀드, 네모 = 벽 딛기/짚기, X = 허공, 흰 테두리가 더 있는 동그라미 = 홀드라고 했지만 아는 홀드가 없는 곳. "
        "영상 프레임이 없는 행은 빈 벽 사진에 자세 뼈대를 그렸음(실제 칸은 도착 자세, 나머지는 출발 자세). "
        "노란 십자 = 탑(그 시도에서 닿은 가장 높은 홀드 점). 흰 점 = 홀드 점. 힘 = 손에 걸리는 최대 힘(체중 배수). "
        f"1 arm당 = (0.05 + 힘) ÷ 나아간 거리, 작을수록 효율적. 앞의 {LONG}개는 효율 추천이 가장 멀리 뻗는 행.</p>" + "".join(cards))
pathlib.Path("tf_misses/eff_pairs.html").write_text(html, encoding="utf-8"); print(len(show), "cards of", len(rows), round(len(html) / 1e6, 1), "MB")
