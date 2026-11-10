"""10/26~27 홀드 유형 실험 Q&A 노션용 그림 -> out/notion_qa/
  python scripts/notion_qa_figs.py
데이터: out/server_1026/results/runs.csv, hold_1026_meta.csv, 실행된 노트북의 학습 로그(step 100 마다 loss).
"""
import json, os, re, math, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = "out/server_1026"; OUT = "out/notion_qa"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11})
TYPES = ["jug", "crimp", "sloper", "pinch", "pocket", "volume", "chip"]; RARE = ["chip", "crimp", "pinch", "pocket"]
KO = dict(jug="저그", crimp="크림프", sloper="슬로퍼", pinch="핀치", pocket="포켓", volume="볼륨", chip="코딱지")
C = dict(base="#4c72b0", multi="#dd8452", multi_vote="#937860", **{"base+depth": "#8fb0dc", "multi+depth": "#f1b98c"})
LAB = {"base": "증강 없음", "multi": "증강(다른 각도)", "multi_vote": "증강 + 투표", "base+depth": "증강 없음 + 깊이", "multi+depth": "증강 + 깊이"}
save = lambda f, n: (f.savefig(os.path.join(OUT, n), bbox_inches="tight", facecolor="white"), plt.close(f), print("->", n))

meta = pd.read_csv(f"{R}/hold_1026_meta.csv"); runs = pd.read_csv(f"{R}/results/runs.csv")

# 1. 데이터 EDA: 서로 다른 홀드(벽별 누적) + 증강 후 crop 수
rep = meta[meta.view == "rep"]; tab = rep.pivot_table(index="type", columns="wall", values="idx", aggfunc="count", fill_value=0).reindex(TYPES)
f, ax = plt.subplots(1, 2, figsize=(12, 3.6)); b = np.zeros(len(TYPES))
for k, w in enumerate(tab.columns):
    ax[0].bar([KO[t] for t in TYPES], tab[w], bottom=b, label=w.replace("W1026_", "벽 "), color=plt.cm.Blues(0.35 + 0.13 * k)); b += tab[w].values
for i, t in enumerate(TYPES): ax[0].text(i, b[i] + 3, int(b[i]), ha="center", fontsize=9, color="#c0392b" if t in RARE else "black", fontweight="bold")
ax[0].set_title("서로 다른 홀드 수 (현장 정답 사진, 541개)"); ax[0].legend(fontsize=8, ncol=5, loc="upper right", frameon=False); ax[0].set_ylim(0, 200)
for lbl in ax[0].get_xticklabels():
    if lbl.get_text() in [KO[t] for t in RARE]: lbl.set_color("#c0392b")
crops = meta.groupby("type").size().reindex(TYPES); ax[1].bar([KO[t] for t in TYPES], crops, color="#dd8452")
for i, v in enumerate(crops): ax[1].text(i, v + 30, f"{v:,}", ha="center", fontsize=9)
ax[1].set_title("증강(다른 각도) 후 crop 수 (7,192장, 홀드당 평균 13장)"); ax[1].set_ylim(0, 2400)
save(f, "fig1_data.png")

# 2. 학습률 스케줄(OneCycle) + 학습 손실 곡선
def onecycle(total=600, mx=1e-4, pct=0.1, div=25, fdiv=1e4):
    up = int(pct * total) - 1; lo = mx / div; end = lo / fdiv; out = []
    for s in range(total):
        if s <= up: p = s / up; out.append(lo + (mx - lo) * (1 - math.cos(math.pi * p)) / 2)
        else: p = (s - up) / (total - 1 - up); out.append(end + (mx - end) * (1 + math.cos(math.pi * p)) / 2)
    return np.array(out)
logs = {}
for nb in ("hold_type_1026.ipynb", "hold_type_1026_depth.ipynb"):
    for c in json.load(open(f"{R}/{nb}", encoding="utf-8"))["cells"]:
        for o in c.get("outputs", []):
            for m in re.finditer(r"\[(W1026_\d) ([\w+]+)\] step (\d+)/600\s+loss ([\d.]+)", "".join(o.get("text", ""))):
                logs.setdefault((m[1], m[2]), {})[int(m[3])] = float(m[4])
f, ax = plt.subplots(1, 2, figsize=(12, 3.6)); lr = onecycle()
ax[0].plot(np.arange(1, 601), lr * 1e4, color="#4c72b0", lw=2); ax[0].axvline(60, color="gray", ls=":", lw=1)
ax[0].text(64, 0.55, "워밍업 60 step\n(4e-6 → 1e-4)", fontsize=8.5); ax[0].text(330, 0.62, "코사인 감소\n(1e-4 → 4e-10)", fontsize=8.5)
ax[0].set_xlabel("step"); ax[0].set_ylabel("학습률 (×1e-4)"); ax[0].set_title("학습률 스케줄: OneCycle, 최대 1e-4 (AdamW)")
for (w, cnd), d in sorted(logs.items()):
    s = sorted(d); ax[1].plot(s, [d[k] for k in s], "-o", ms=2.5, lw=1, alpha=.75, color=C.get(cnd, "gray"), label=LAB.get(cnd, cnd))
h, l = ax[1].get_legend_handles_labels(); u = dict(zip(l, h)); ax[1].legend(u.values(), u.keys(), fontsize=8, frameon=False)
ax[1].axhline(0.254, color="#c0392b", ls="--", lw=1); ax[1].text(330, 0.15, "이론 최저 0.254 (label smoothing 0.05, 7클래스)", color="#c0392b", fontsize=8)
ax[1].set_ylim(0, 1.2); ax[1].set_xlabel("step (100 step 평균)"); ax[1].set_ylabel("학습 손실 (CE)")
ax[1].set_title(f"학습 손실 곡선: {len(logs)}회 학습, 폭발·NaN 없음, 200 step 이후 평탄")
save(f, "fig2_lr_loss.png")

# 3. 조건별 결과 (벽 5개 평균) + 벽별 흔들림
order = ["base", "multi", "multi_vote", "base+depth", "multi+depth"]
r = runs[(runs.steps == 600) & runs.exp.isin(["aug", "depth"])]; s = r.groupby("cond")[["acc", "macro_f1", "rare_recall"]].mean().reindex(order)
f, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1.5, 1])); xs = np.arange(3); wd = 0.16
for k, c in enumerate(order):
    v = s.loc[c].values; ax[0].bar(xs + (k - 2) * wd, v, wd, color=C[c], label=LAB[c])
    for x, y in zip(xs + (k - 2) * wd, v): ax[0].text(x, y + .01, f"{y:.2f}", ha="center", fontsize=7)
ax[0].axhline(0.475, color="gray", ls=":", lw=1); ax[0].text(2.45, 0.485, "10/26 모델 정확도\n(G05 기준)", fontsize=7.5, color="gray")
ax[0].set_xticks(xs); ax[0].set_xticklabels(["정확도", "macro-F1", "드문 유형 재현율"]); ax[0].set_ylim(0, .7); ax[0].legend(fontsize=8, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1))
ax[0].set_title("실험 1·3 결과 (벽 하나씩 빼기, 벽 5개 평균)")
pv = r.pivot_table(index="wall", columns="cond", values="acc")[order]
for k, c in enumerate(order): ax[1].scatter(np.full(len(pv), k) + np.random.default_rng(k).uniform(-.08, .08, len(pv)), pv[c], color=C[c], s=28, zorder=3)
for w in pv.index: ax[1].plot(range(len(order)), pv.loc[w], color="#bbb", lw=.7, zorder=1); ax[1].text(4.15, pv.loc[w, "multi+depth"], w.replace("W1026_", "벽 "), fontsize=7.5, va="center")
ax[1].set_xticks(range(len(order))); ax[1].set_xticklabels([LAB[c] for c in order], rotation=30, ha="right", fontsize=8); ax[1].set_ylabel("정확도")
ax[1].set_title("벽별 정확도: 조건 차이보다 벽 차이가 큼 (34~69%)")
save(f, "fig3_results.png")

# 4. 유형별 재현율
rc = r.groupby("cond")[[f"rec_{t}" for t in TYPES]].mean().reindex(["base", "multi", "base+depth"])
f, ax = plt.subplots(figsize=(10, 3.4)); xs = np.arange(len(TYPES)); wd = .27
for k, c in enumerate(rc.index): ax.bar(xs + (k - 1) * wd, rc.loc[c], wd, color=C[c], label=LAB[c])
ax.set_xticks(xs); ax.set_xticklabels([KO[t] for t in TYPES]); ax.set_ylabel("재현율"); ax.set_ylim(0, 1); ax.legend(fontsize=8, frameon=False, ncol=3)
for lbl in ax.get_xticklabels():
    if lbl.get_text() in [KO[t] for t in RARE]: lbl.set_color("#c0392b")
ax.set_title("유형별 재현율: 볼륨·슬로퍼·코딱지는 0.6 이상, 크림프는 0.2 안팎 (빨강 = 드문 유형)")
save(f, "fig4_recall.png")

# 5. 드문 유형 라벨 수 곡선 (실험 2)
cu = runs[(runs.exp == "curve") & (runs.steps == 600)].groupby("frac")[["n_rare_holds", "rare_recall", "acc"] + [f"rec_{t}" for t in RARE]].mean()
f, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(cu.n_rare_holds, cu.rare_recall, "o-", color="#c0392b", lw=2.2, ms=7, label="드문 유형 평균")
for t in RARE: ax.plot(cu.n_rare_holds, cu[f"rec_{t}"], ".--", alpha=.55, label=KO[t])
for x, y in zip(cu.n_rare_holds, cu.rare_recall): ax.text(x, y + .03, f"{y:.2f}", ha="center", fontsize=9, color="#c0392b", fontweight="bold")
ax2 = ax.twinx(); ax2.plot(cu.n_rare_holds, cu.acc, "s:", color="gray", ms=4, label="전체 정확도"); ax2.set_ylim(0, 1); ax2.set_ylabel("전체 정확도", color="gray"); ax2.spines["right"].set_visible(True)
ax.set_xlabel("학습에 쓴 드문 유형 서로 다른 홀드 수 (25/50/75/100%)"); ax.set_ylabel("재현율"); ax.set_ylim(0, 1)
ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2); ax.set_title("실험 2: 드문 유형 라벨 수 ↑ → 재현율 계속 ↑ (아직 포화 안 됨)")
save(f, "fig5_curve.png")
