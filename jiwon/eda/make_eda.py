"""박지원 실험 데이터 EDA 그림 (10/25~11/06 에 쓴 데이터).

입력 (원래 작업 폴더 ROOT 기준, 저장소에는 없음):
  data/public/panclimb/{train,valid,test}/_annotations.coco.json   공개 PanClimb (12유형 + volume)
  data/public/merged/merged.json                                   공개 홀드 분할 데이터 합본 (hold/volume)
  data/labels/field_1026/field_1026_reviewed.json                  우리 암장 사진 7장 홀드 유형 (자동 제안 + 사람 검수)
  out/sheet_backup_1106_1554.json                                  다음 자세 동작 시퀀스 라벨 시트 (11/06 15:54)
실행:
  python make_eda.py --root <지원_ai실험 폴더> --out figures
출력: figures/eda_*.png, figures/eda_summary.json
"""
import argparse, json, os, collections as C
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GRAY, GREEN, RED = "#3b6fb6", "#e08a2e", "#9aa0a6", "#3c9a5f", "#c8483d"

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", default="figures")
a = ap.parse_args()
R = lambda *p: os.path.join(a.root, *p)
os.makedirs(a.out, exist_ok=True)
S = {}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, name), dpi=150)
    plt.close(fig)


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- 1. 홀드 유형 분포: 공개 vs 우리 벽
pan = {"images": [], "annotations": []}
for sp in ["train", "valid", "test"]:
    d = load(R("data/public/panclimb", sp, "_annotations.coco.json"))
    cat = {c["id"]: c["name"] for c in d["categories"]}
    off = len(pan["images"])
    pan["images"] += [dict(i, _sp=sp) for i in d["images"]]
    pan["annotations"] += [dict(x, _name=cat[x["category_id"]], _img=(sp, x["image_id"])) for x in d["annotations"]]
img_wh = {}
for sp in ["train", "valid", "test"]:
    for i in load(R("data/public/panclimb", sp, "_annotations.coco.json"))["images"]:
        img_wh[(sp, i["id"])] = (i["width"], i["height"])

field = load(R("data/labels/field_1026/field_1026_reviewed.json"))
f_ann = field["annotations"]
f_wh = {i["id"]: (i["width"], i["height"]) for i in field["images"]}

types = ["jug", "sloper", "crimp", "pinch", "pocket", "volume", "chip"]
pan_map = {"jug": "jug", "sloper": "sloper", "crimp": "crimp", "pinch": "pinch", "pocket": "pocket", "volume": "volume"}
pan_cnt = C.Counter(pan_map.get(x["_name"], "기타") for x in pan["annotations"] if x["_name"] not in ("holds", "tape"))
our_cnt = C.Counter(x["attributes"].get("hold_type", "unknown") for x in f_ann)
S["panclimb"] = {"images": len(pan["images"]), "annotations": len(pan["annotations"]),
                 "by_class": dict(C.Counter(x["_name"] for x in pan["annotations"]).most_common())}
S["ours_field_1026"] = {"images": len(field["images"]), "holds": len(f_ann), "by_type": dict(our_cnt.most_common())}

labels = types + ["기타"]   # PanClimb 기타 = ledge, downhold, sidepull, jib, undercling (쓰는 방향 기준 이름)
pt = sum(pan_cnt[t] for t in labels)
ot = sum(our_cnt.get(t, 0) for t in types) + sum(v for k, v in our_cnt.items() if k not in types)
pv = [pan_cnt[t] / pt * 100 for t in labels]
ov = [our_cnt.get(t, 0) / ot * 100 for t in types] + [sum(v for k, v in our_cnt.items() if k not in types) / ot * 100]
fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(labels)); w = 0.38
ax.bar(x - w / 2, pv, w, color=GRAY, label=f"PanClimb 공개 (유형 라벨 {pt:,}개)")
ax.bar(x + w / 2, ov, w, color=BLUE, label=f"우리 암장 검수본 ({ot}개)")
ax.set_xticks(x, labels[:-1] + ["기타\n(ledge·sidepull 등)"]); ax.set_ylabel("비율 (%)")
ax.set_title("홀드 유형 분포: 공개 데이터와 우리 벽이 다르다 (sloper·volume 이 훨씬 많음)")
ax.legend(frameon=False)
for i, (p, o) in enumerate(zip(pv, ov)):
    ax.text(i + w / 2, o + 0.6, f"{o:.0f}", ha="center", fontsize=8, color=BLUE)
save(fig, "eda_01_holdtype_public_vs_ours.png")

# ---------------------------------------------------------------- 2. 홀드 크기·밀도
def rel_area(anns, wh_of):
    return np.array([x["area"] / (wh_of(x)[0] * wh_of(x)[1]) * 100 for x in anns if x["area"] > 0])

pan_hold = [x for x in pan["annotations"] if x["_name"] not in ("tape",)]
pr = rel_area(pan_hold, lambda x: img_wh[x["_img"]])
mg = load(R("data/public/merged/merged.json"))
mg_wh = {i["id"]: (i["width"], i["height"]) for i in mg["images"]}
mr = rel_area([x for x in mg["annotations"]], lambda x: mg_wh[x["image_id"]])
orr = rel_area(f_ann, lambda x: f_wh[x["image_id"]])
per_img = {
    "PanClimb": list(C.Counter(x["_img"] for x in pan_hold).values()),
    "공개 분할 합본": list(C.Counter(x["image_id"] for x in mg["annotations"]).values()),
    "우리 암장": list(C.Counter(x["image_id"] for x in f_ann).values()),
}
S["hold_size_pct_of_image_median"] = {"PanClimb": float(np.median(pr)), "merged": float(np.median(mr)), "ours": float(np.median(orr))}
S["holds_per_image_median"] = {k: float(np.median(v)) for k, v in per_img.items()}
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
bins = np.linspace(-3.5, 1.5, 41)
for arr, c, n in [(pr, GRAY, "PanClimb"), (mr, ORANGE, "공개 분할 합본"), (orr, BLUE, "우리 암장")]:
    axs[0].hist(np.log10(arr), bins=bins, color=c, alpha=0.55, density=True, label=f"{n} (가운데 {np.median(arr):.2f}%)")
tv = [-3, -2, -1, 0, 1]
axs[0].set_xticks(tv, ["0.001", "0.01", "0.1", "1", "10"])
axs[0].set_xlabel("홀드 넓이 / 사진 넓이 (%, 로그 눈금)"); axs[0].set_ylabel("밀도")
axs[0].set_title("홀드 크기: 우리 사진은 벽 전체를 찍어 홀드가 작다"); axs[0].legend(frameon=False, fontsize=8)
axs[1].boxplot(list(per_img.values()), labels=list(per_img.keys()), showfliers=False)
axs[1].set_ylabel("사진 한 장의 홀드 수"); axs[1].set_title("사진당 홀드 수")
save(fig, "eda_02_hold_size_density.png")

# ---------------------------------------------------------------- 3. 자동 제안 vs 사람 검수 (우리 벽)
pairs = [(x["attributes"].get("auto_type"), x["attributes"].get("hold_type")) for x in f_ann
         if x["attributes"].get("auto_type") and x["attributes"].get("hold_type") not in (None, "unknown")]
cls = ["jug", "sloper", "crimp", "pinch", "pocket", "chip", "volume"]
M = np.zeros((len(cls), len(cls)), int)
for au, hu in pairs:
    if au in cls and hu in cls:
        M[cls.index(hu), cls.index(au)] += 1
acc = np.trace(M) / M.sum()
S["auto_vs_review"] = {"n": int(M.sum()), "accuracy": float(acc),
                       "per_class_recall": {c: float(M[i, i] / M[i].sum()) if M[i].sum() else None for i, c in enumerate(cls)}}
fig, ax = plt.subplots(figsize=(6.2, 5.4))
Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
for i in range(len(cls)):
    for j in range(len(cls)):
        if M[i, j]:
            ax.text(j, i, M[i, j], ha="center", va="center", fontsize=8, color="white" if Mn[i, j] > 0.5 else "black")
ax.set_xticks(range(len(cls)), cls, rotation=45); ax.set_yticks(range(len(cls)), cls)
ax.set_xlabel("자동 제안 (모델)"); ax.set_ylabel("사람 검수 (정답)")
ax.set_title(f"홀드 유형 자동 제안 vs 사람 검수 — 일치 {acc*100:.0f}% (n={M.sum()})")
save(fig, "eda_03_auto_vs_review_confusion.png")

# ---------------------------------------------------------------- 4~7. 다음 자세 동작 데이터
rows = load(R("out/sheet_backup_1106_1554.json"))["rows"]
S["seq_sheet"] = {"rows": len(rows), "status": dict(C.Counter(r["status"] for r in rows))}
done = [r for r in rows if r["status"] == "done"]
vids = C.Counter(r["video_id"] for r in done)
S["seq_done"] = {"moves": len(done), "videos": len(vids), "attempts": len({r["attempt_id"] for r in done}),
                 "moves_per_video_median": float(np.median(list(vids.values())))}

# 4. 동작 수·길이·끝남
dur = np.array([int(r["n_frames"]) / float(r["fps"] or 30) for r in done if r["n_frames"] and r["fps"]])
att_end = {}
for r in done:
    att_end[r["attempt_id"]] = r["end_type"] or "미기록"
S["seq_done"]["move_sec_median"] = float(np.median(dur))
S["seq_done"]["attempt_end"] = dict(C.Counter(att_end.values()))
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
axs[0].hist(list(vids.values()), bins=20, color=BLUE)
axs[0].set_title(f"영상당 동작 수 (영상 {len(vids)}개, 가운데 {np.median(list(vids.values())):.0f})"); axs[0].set_xlabel("동작 수")
axs[1].hist(np.clip(dur, 0, 6), bins=30, color=BLUE)
axs[1].set_title(f"한 동작 길이 (가운데 {np.median(dur):.2f}초)"); axs[1].set_xlabel("초 (6초 이상은 6에)")
ec = C.Counter(att_end.values()).most_common()
axs[2].bar([k for k, _ in ec], [v for _, v in ec], color=[GREEN if k == "top" else RED if k == "fall" else GRAY for k, _ in ec])
axs[2].set_title(f"시도가 끝난 방식 (시도 {len(att_end)}개)")
save(fig, "eda_04_moves_length_end.png")

# 5. 움직인 손발
limbs = ["왼손", "오른손", "왼발", "오른발"]
nmov = C.Counter(len(r["moved"].split("+")) for r in done if r["moved"])
single = C.Counter(r["moved"] for r in done if r["moved"] in limbs)
S["seq_done"]["limbs_moved_count"] = dict(sorted(nmov.items()))
S["seq_done"]["single_limb"] = dict(single)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
ks = sorted(nmov)
axs[0].bar([f"{k}개" for k in ks], [nmov[k] for k in ks], color=BLUE)
for i, k in enumerate(ks):
    axs[0].text(i, nmov[k], f"{nmov[k]/len(done)*100:.0f}%", ha="center", va="bottom", fontsize=9)
axs[0].set_title("한 동작에서 움직인 손발 수")
axs[1].bar(limbs, [single[k] for k in limbs], color=[BLUE, BLUE, ORANGE, ORANGE])
axs[1].set_title("한 손발 동작: 손발별 (손·발 거의 반반)")
save(fig, "eda_05_limbs_moved.png")

# 6. 접촉 종류 (H 홀드, W 벽, A 허공) — 동작 끝(B) 기준, 손발별
names = {"H": "홀드", "W": "벽", "A": "허공"}
tab = np.zeros((4, 3))
trans = C.Counter()
for r in done:
    a_ct, b_ct = r["a_ct"], r["b_ct"]
    if len(b_ct) != 4:
        continue
    for i, c in enumerate(b_ct):
        if c in "HWA":
            tab[i, "HWA".index(c)] += 1
    for i, flag in enumerate(["lh", "rh", "lf", "rf"]):
        if r[flag] == "TRUE" and len(a_ct) == 4 and a_ct[i] in "HWA" and b_ct[i] in "HWA":
            trans[(names[a_ct[i]], names[b_ct[i]])] += 1
share = tab / tab.sum(1, keepdims=True) * 100
S["seq_done"]["end_contact_pct_by_limb"] = {l: dict(zip(["H", "W", "A"], map(float, share[i]))) for i, l in enumerate(limbs)}
S["seq_done"]["moved_limb_transitions"] = {f"{k[0]}→{k[1]}": v for k, v in trans.most_common()}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
left = np.zeros(4)
for j, (c, col) in enumerate(zip("HWA", [BLUE, ORANGE, GRAY])):
    axs[0].barh(limbs, share[:, j], left=left, color=col, label=names[c])
    left += share[:, j]
axs[0].invert_yaxis(); axs[0].set_xlabel("%")
axs[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
foot_off = (share[2, 1:].sum() + share[3, 1:].sum()) / 2
hand_off = (share[0, 1:].sum() + share[1, 1:].sum()) / 2
axs[0].set_title(f"동작 끝에서 손발이 닿은 곳 — 홀드 밖: 손 {hand_off:.0f}%, 발 {foot_off:.0f}%")
tk = trans.most_common(6)
axs[1].barh([f"{a}→{b}" for (a, b), _ in tk], [v for _, v in tk], color=BLUE)
axs[1].invert_yaxis(); axs[1].set_title("움직인 손발의 접촉 변화 (상위 6)")
save(fig, "eda_06_contacts.png")

# 7. 자동 제안 → 사람 검수 진행 상황
st = C.Counter(r["status"] for r in rows)
flags = C.Counter(f for r in rows for f in (r["flag"] or "").split(",") if f)
S["seq_sheet"]["flags"] = dict(flags.most_common())
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
axs[0].pie([st.get("done", 0), st.get("excluded", 0), st.get("auto", 0)], labels=["검수 완료", "제외", "아직 자동 제안"],
           colors=[GREEN, RED, GRAY], autopct="%1.0f%%", startangle=90, wedgeprops=dict(width=0.45))
axs[0].set_title(f"자동으로 나눈 동작 {len(rows):,}줄의 검수 상태")
fk = flags.most_common(5)
axs[1].barh([k for k, _ in fk], [v for _, v in fk], color=GRAY)
axs[1].invert_yaxis(); axs[1].set_title(f"자동 표시된 문제 (전체 {len(rows):,}줄)")
save(fig, "eda_07_auto_proposal_review.png")

with open(os.path.join(a.out, "eda_summary.json"), "w", encoding="utf-8") as f:
    json.dump(S, f, ensure_ascii=False, indent=1)
print(json.dumps(S, ensure_ascii=False, indent=1)[:3000])
