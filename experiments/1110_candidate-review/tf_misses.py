"""Transformer misses on test v2 single limb -> hold rows (not in top 10): reasons + pictures. (11/09)
Trains one net like tf_curve.py (all train videos, seed 0), then for every single->hold test row outside the top 10 writes
run/tf_misses/<n>_<row_id>.jpg: start frame, moving limb start (blue), true target (green ring), the 10 candidates
(red numbers = rank, only those moving the same limb; grey = other limbs), touched hold points (small white).
Summary: run/tf_misses/summary.txt + sheet_<k>.jpg contact sheets.
Usage (from run/, R = <repo>): PYTHONPATH=$R/src python $R/experiments/1110_candidate-review/tf_misses.py
"""
import sys, csv, pathlib, numpy as np, knn
from PIL import Image, ImageDraw, ImageFont
sys.argv = sys.argv[:1]
import tf_curve as T

OUT = pathlib.Path("tf_misses"); OUT.mkdir(exist_ok=True)
LIMB = ["왼손", "오른손", "왼발", "오른발"]
font = ImageFont.truetype("malgun.ttf", 20); big = ImageFont.truetype("malgun.ttf", 26)

D = knn.load(); d = np.load("moves.npz"); ok = np.where(knn.ok_rows(d))[0]
CSV = list(csv.DictReader(open("moves.csv", encoding="utf-8")))
te = np.where(D["test"])[0]; trv = np.unique(D["vid"][D["train"]]); tr = np.where(np.isin(D["vid"], trv))[0]
import pickle
CP = OUT / "cands.pkl"                                          # cached: training takes minutes
if CP.exists(): C = pickle.load(open(CP, "rb"))
else: C = dict(zip(te, T.tf_cands(T.train(D, tr, seed=0), D, te))); pickle.dump(C, open(CP, "wb"))
single = [i for i in te if T.kind(D, i) == "single -> hold"]
ranks = {i: T.rank(D, i, C[i]) for i in single}
miss = [i for i in single if ranks[i] >= 10]
lines = [f"single->hold test rows {len(single)}: hit@3 {np.mean([ranks[i] < 3 for i in single]):.3f}  "
         f"hit@10 {np.mean([ranks[i] < 10 for i in single]):.3f}  misses (not in top 10) {len(miss)}", ""]
why = {}
for n, i in enumerate(sorted(miss, key=lambda i: (D["vid"][i], i))):
    k = ok[i]; r = CSV[k]; l = int(np.where(D["mv"][i])[0][0]); tgt = D["eb"][i][l]
    same = [(c[1][l], j) for j, c in enumerate(C[i]) if c[0].sum() == 1 and c[0][l]]
    dist = min([np.linalg.norm(p - tgt) for p, _ in same], default=np.inf)
    hd = np.linalg.norm(D["holds"][i] - tgt, axis=1); hold_ok = hd.min() < knn.HIT
    reach = np.linalg.norm(tgt - D["ea"][i][l])
    if not hold_ok: w = "정답 지점이 홀드 점 목록에 없음"
    elif not same: w = "그 손발을 옮기는 후보가 10개 중 없음"
    elif dist < 0.3: w = "근처 홀드를 골랐음 (0.15~0.3 arm 차이)"
    else: w = "그 손발은 맞췄지만 다른 홀드로 보냄"
    why.setdefault(w, []).append(i)
    lines.append(f"{n:3d} {r['row_id']:22s} {LIMB[l]} {r['a_ct']}->{r['b_ct']} 이동 {reach:.2f} arm | 같은 손발 후보 {len(same)}개, "
                 f"가장 가까운 후보 {dist:.2f} arm | {w}")
    # picture
    f = pathlib.Path("out/viz") / f"{r['video_id']}_{r['from_frame']}.jpg"
    if not f.exists():                                                   # no label viz: the clean wall frame of the video
        f = next((q for q in pathlib.Path("..").glob(f"holdclick*/{r['video_id']}.jpg")), f)
    H = int(np.load(f"out/{r['video_id']}.npz")["hw"][0])                 # pose frame size; viz jpgs are smaller
    im = Image.open(f).convert("RGB") if f.exists() else Image.new("RGB", (int(H * 9 / 16), H), (40, 40, 40))
    sc = im.height / H; arm, com = float(d["arm_px"][k]) * sc, d["com_a_px"][k] * sc
    px = lambda p: tuple((np.asarray(p) * arm + com).tolist())
    dr = ImageDraw.Draw(im)
    for h in D["holds"][i]: x, y = px(h); dr.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(255, 255, 255), width=2)
    for j, c in enumerate(C[i]):
        mvl = int(np.where(c[0])[0][0]) if c[0].sum() == 1 else -1
        if mvl == l:
            x, y = px(c[1][l]); dr.ellipse([x - 14, y - 14, x + 14, y + 14], outline=(255, 40, 40), width=4)
            dr.text((x + 14, y - 14), str(j + 1), fill=(255, 40, 40), font=big, stroke_width=3, stroke_fill=(0, 0, 0))
    sx, sy = px(D["ea"][i][l]); tx, ty = px(tgt)
    dr.line([sx, sy, tx, ty], fill=(0, 255, 80), width=4)
    dr.ellipse([sx - 10, sy - 10, sx + 10, sy + 10], fill=(40, 120, 255))
    dr.ellipse([tx - 22, ty - 22, tx + 22, ty + 22], outline=(0, 255, 80), width=6)
    cx, cy = px(D["ea"][i].mean(0)); R = 3.2 * arm
    if cx - R < im.width and cx + R > 0: im = im.crop((int(max(0, cx - R)), int(max(0, cy - R * 1.2)), int(min(im.width, cx + R)), int(min(im.height, cy + R * 1.2))))
    dr = ImageDraw.Draw(im)
    dr.text((8, 8), f"#{n} {LIMB[l]} | {w}", fill=(255, 255, 0), font=font, stroke_width=3, stroke_fill=(0, 0, 0))
    im.thumbnail((480, 640)); im.save(OUT / f"{n:03d}_{r['row_id']}.jpg", quality=85)
lines += ["", "reasons:"] + [f"  {w}: {len(v)}" for w, v in sorted(why.items(), key=lambda t: -len(t[1]))]
txt = "\n".join(lines); open(OUT / "summary.txt", "w", encoding="utf-8").write(txt + "\n"); print(txt)
files = sorted(OUT.glob("[0-9]*.jpg"))
for s in range(0, len(files), 20):
    sheet = Image.new("RGB", (5 * 300, 4 * 400), (20, 20, 20))
    for j, fp in enumerate(files[s:s + 20]):
        t = Image.open(fp); t.thumbnail((300, 400)); sheet.paste(t, ((j % 5) * 300, (j // 5) * 400))
    sheet.save(OUT / f"sheet_{s // 20 + 1}.jpg", quality=85)

# same rows scored by whole hold region (official rule) and by a looser 0.3 arm distance
def rank_by(i, ok_fn):
    l = int(np.where(D["mv"][i])[0][0])
    return next((j for j, c in enumerate(C[i]) if c[0].sum() == 1 and c[0][l] and ok_fn(c[1][l], D["eb"][i][l], i)), np.inf)
reg = [i for i in single if D["regions"][i] is not None]
rr = [rank_by(i, lambda p, t, i: knn.which_hold(t, D["regions"][i]) >= 0 and knn.which_hold(p, D["regions"][i]) == knn.which_hold(t, D["regions"][i])) for i in reg]
r3 = [rank_by(i, lambda p, t, i: np.linalg.norm(p - t) < 0.3) for i in single]
r0 = [ranks[i] for i in reg]; rr, r3, r0 = map(np.array, (rr, r3, r0))
extra = [f"", f"rescoring single->hold:",
         f"  0.15 arm (current)        {len(single)} rows  @3 {np.mean([ranks[i] < 3 for i in single]):.3f}  @10 {np.mean([ranks[i] < 10 for i in single]):.3f}",
         f"  0.30 arm                  {len(single)} rows  @3 {(r3 < 3).mean():.3f}  @10 {(r3 < 10).mean():.3f}",
         f"  rows with hold regions    {len(reg)} rows  0.15 arm @3 {(r0 < 3).mean():.3f} @10 {(r0 < 10).mean():.3f} | same region @3 {(rr < 3).mean():.3f} @10 {(rr < 10).mean():.3f}",
         f"  region target not on any region: {sum(knn.which_hold(D['eb'][i][int(np.where(D['mv'][i])[0][0])], D['regions'][i]) < 0 for i in reg)}"]
print("\n".join(extra)); open(OUT / "summary.txt", "a", encoding="utf-8").write("\n".join(extra) + "\n")
