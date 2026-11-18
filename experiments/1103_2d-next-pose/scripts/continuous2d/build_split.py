import re
import sys
import random
import pandas as pd

src, out_csv, out_table, out_report, prev_table, out_issues = sys.argv[1:7]
SEED = 42
pd.set_option("display.width", 400)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.max_rows", 1000)

raw = pd.read_csv(src)
DROP = {"IMG_7095.MOV", "Untitled (1).mp4"} # 벽만 찍힌 영상, 출처 모르는 영상 (11/03. 11/04 CSV부터 이름에 띄어쓰기)
# 한 영상에 실패 시도와 성공 시도가 섞임: 성공 시도(동작+탑)만 성공으로 쓰고, 앞에 동작 구간이 없는 실패구간은 안 씀 (11/04)
MIXED = {"ㅇㄹㄹ2.mp4", "IMG_7290.MOV"}
# 같은 날 찍은 다른 묶음으로 옮김 (11/04)
MOVE_GROUP = {"IMG_7268.MOV": "IMG7202-7231"}
# 라벨 구간 안에서도 카메라가 움직이는 영상: 카메라 움직임까지 동작으로 배우므로 안 씀 (v6, 11/04)
# 배경(사람 상자 밖) 차이로 확인: 이 셋은 9~22, 고정 카메라는 1~5. IMG_3684(살짝 흔들림)·ㅇㄹㄹ3(구간 밖에서만 움직임)은 남김
CAMERA_MOVE = {"2026_06_27 22_35 (1).mp4", "IMG_4904.MOV", "IMG_7109.MOV"}
is_kakao = (raw["file_name"].str.contains("kakao", case=False, na=False)
            | raw["file_name"].str.contains("_talkv_", na=False)
            | raw["file_name"].isin(DROP))
df = raw[~is_kakao].copy()
rep = []
rep.append(f"원본 {raw.shape[0]}행 / 영상 {raw.video_id.nunique()}개")
rep.append(f"카톡(KakaoTalk_ + _talkv_) 삭제: {is_kakao.sum()}행 / 영상 {raw.loc[is_kakao, 'video_id'].nunique()}개")
rep.append(f"남은 것: {df.shape[0]}행 / 영상 {df.video_id.nunique()}개\n")

# ---------- per-video summary ----------
rows = []
for vid, g in df.groupby("video_id", sort=False):
    fps = float(g.fps.iloc[0])
    mv = g[g.seg_type == "move"].sort_values("start_frame")
    tp = g[g.seg_type == "top"].sort_values("start_frame")
    fl = g[g.seg_type == "fail"].sort_values("start_frame")
    notes = " | ".join(sorted(set(g.note.dropna().astype(str))))
    last_mv_end = mv.end_frame.max() if len(mv) else None
    top_gap = (tp.start_frame.iloc[0] - last_mv_end) / fps if len(tp) and len(mv) else None
    fail_gap = (fl.start_frame.iloc[0] - last_mv_end) / fps if len(fl) and len(mv) else None
    use_sec = (mv.n_frames.sum() + tp.n_frames.sum()) / fps
    # 실패구간 중 하나라도 앞에 동작 구간이 있어야 평가 B에 쓸 수 있다
    fail_after_move = bool(len(fl) and len(mv) and mv.start_frame.min() < fl.start_frame.max())
    rows.append(dict(
        video_id=vid, file_name=g.file_name.iloc[0], worker=g.worker.iloc[0], verdict=g.verdict.iloc[0],
        handheld=bool(g.handheld.iloc[0]), trash_reason=g.trash_reason.dropna().iloc[0] if g.trash_reason.notna().any() else None,
        no_fail_reason=g.no_fail_reason.dropna().iloc[0] if g.no_fail_reason.notna().any() else None,
        fps=fps, total_frames=int(g.total_frames.iloc[0]), n_move=len(mv), n_top=len(tp), n_fail=len(fl),
        top_gap=None if top_gap is None else round(top_gap, 2),
        fail_gap=None if fail_gap is None else round(fail_gap, 2),
        use_sec=round(use_sec, 1), notes=notes, fail_after_move=fail_after_move,
        min_move_sec=round((mv.n_frames / fps).min(), 2) if len(mv) else None,
    ))
V = pd.DataFrame(rows)

def section(title, frame, cols=None):
    rep.append(f"=== {title}: {len(frame)}개 ===")
    if len(frame):
        rep.append((frame[cols] if cols else frame).to_string(index=False))
    rep.append("")

base = ["file_name", "worker", "verdict"]

# ---------- checks ----------
section("판정은 성공/실패인데 구간이 하나도 없음", V[(V.verdict != "trash") & (V.n_move + V.n_top + V.n_fail == 0)], base + ["notes"])
section("성공인데 동작 구간 없음", V[(V.verdict == "success") & (V.n_move == 0)], base + ["n_top", "notes"])
section("성공인데 탑 구간 없음", V[(V.verdict == "success") & (V.n_top == 0)], base + ["n_move", "handheld", "notes"])
section("실패인데 탑 구간 있음", V[(V.verdict == "fail") & (V.n_top > 0)], base + ["n_top", "notes"])
section("성공인데 실패구간 있음", V[(V.verdict == "success") & (V.n_fail > 0)], base + ["notes"])
section("탑 구간 2개 이상", V[V.n_top > 1], base + ["n_top"])
section("실패구간 2개 이상", V[V.n_fail > 1], base + ["n_fail", "notes"])
section("실패구간 + '자발' 메모 (의도적 하강인데 실패구간 찍힘)", V[(V.n_fail > 0) & V.notes.str.contains("자발")], base + ["no_fail_reason", "notes"])
section("실패인데 실패구간 없음 (사유별)", V[(V.verdict == "fail") & (V.n_fail == 0)], base + ["no_fail_reason", "handheld", "notes"])
section("메모가 있는 영상 전부", V[V.notes != ""], base + ["handheld", "notes"])
section("탑 시작이 마지막 동작 끝보다 1초 넘게 늦음 (성공, 들고찍음 제외)", V[(V.top_gap > 1) & ~V.handheld].sort_values("top_gap", ascending=False), base + ["top_gap"])
section("실패구간 시작이 마지막 동작 끝보다 1초 넘게 늦음", V[(V.fail_gap > 1)].sort_values("fail_gap", ascending=False), base + ["fail_gap", "handheld"])
section("2초보다 짧은 동작 구간이 있는 영상", V[V.min_move_sec < 2], base + ["n_move", "min_move_sec"])

# segment sanity
seg = df[df.seg_type.notna()].copy()
bad = seg[(seg.end_frame < seg.start_frame) | (seg.end_frame >= seg.total_frames) | (seg.start_frame < 0)
          | ((seg.end_frame - seg.start_frame + 1) != seg.n_frames)]
section("구간 숫자 이상 (끝<시작, 끝>=전체, n_frames 불일치)", bad, ["file_name", "seg_type", "seg_no", "start_frame", "end_frame", "n_frames", "total_frames"])
ov = []
for vid, g in seg[seg.seg_type == "move"].groupby("video_id"):
    g = g.sort_values("start_frame")
    prev = None
    for _, r in g.iterrows():
        if prev is not None and r.start_frame <= prev:
            ov.append(dict(file_name=r.file_name, seg_no=r.seg_no, start=r.start_frame, prev_end=prev))
        prev = r.end_frame
section("동작 구간끼리 겹침", pd.DataFrame(ov))

odd = V[~V.fps.between(29.5, 30.5) & ~V.fps.between(59.5, 60.5)]
section("fps가 30·60이 아님", odd.sort_values("fps"), base + ["fps", "total_frames"])

# duplicates: same total_frames and close fps
dups = []
for tf, g in V.groupby("total_frames"):
    if len(g) > 1:
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g.iloc[i], g.iloc[j]
                if abs(a.fps - b.fps) < 0.5:
                    dups.append(dict(a=a.file_name, b=b.file_name, total_frames=tf, verdict_a=a.verdict, verdict_b=b.verdict, worker_a=a.worker, worker_b=b.worker))
D = pd.DataFrame(dups)
section("총 프레임 수만 같음 (대부분 우연, 참고용)", D)

# name-based copies: "(1)" or "_1." variants
copies = []
names = set(V.file_name)
for n in names:
    for pat, rep_ in [(r" \(1\)(\.\w+)$", r"\1"), (r"\(1\)(\.\w+)$", r"\1"), (r"_1(\.\w+)$", r"\1")]:
        orig = re.sub(pat, rep_, n)
        if orig != n and orig in names:
            a = V[V.file_name == n].iloc[0]
            b = V[V.file_name == orig].iloc[0]
            copies.append(dict(copy=n, orig=orig, frames_copy=a.total_frames, frames_orig=b.total_frames,
                               fps_copy=a.fps, fps_orig=b.fps, verdict_copy=a.verdict, verdict_orig=b.verdict))
section("이름이 사본처럼 생긴 쌍 ((1), _1)", pd.DataFrame(copies))

# explicit likely duplicates: same frame count AND identical fps 30.000 (not iPhone variable rate)
DUP_PAIRS = []

# copy-of naming code vs verdict
cc = []
for _, r in V.iterrows():
    m = re.match(r"Copy of (\d{2})(\d)_([SF])([DJ])([01])(V?)", r.file_name)
    if m:
        want = "success" if m.group(3) == "S" else "fail"
        if r.verdict != want:
            cc.append(dict(file_name=r.file_name, verdict=r.verdict, code=m.group(3) + m.group(4) + m.group(5) + m.group(6), notes=r.notes))
section("영상 이름 코드(S/F)와 판정이 다름", pd.DataFrame(cc))

# ---------- groups ----------
def gkey(name):
    m = re.match(r"Copy of (\d{2})\d_", name)
    if m:
        return f"문제{m.group(1)}"
    m = re.match(r"^(\d{8})_\d{6}", name) or re.match(r"^VID_(\d{8})_", name)
    if m:
        return f"날짜{m.group(1)}"
    m = re.match(r"^(\d{4})_(\d{2})_(\d{2}) ", name)
    if m:
        return f"날짜{m.group(1)}{m.group(2)}{m.group(3)}"
    m = re.match(r"^IMG_(\d+)\.", name, re.I)
    if m:
        return ("IMG", int(m.group(1)))
    m = re.match(r"^(ㅇㄹㄹ|ㅈㅎ|손님영상)\d+\.", name)
    if m:
        return f"이름{m.group(1)}"
    if name.lower().startswith("untitled"):
        return "이름Untitled"
    return f"파일:{name}"

V["gkey"] = V.file_name.map(gkey)
# IMG clusters: consecutive numbers with gap <= 20
imgs = sorted({k[1] for k in V.gkey if isinstance(k, tuple)})
cl, start, prevn = {}, None, None
for n in imgs:
    if prevn is None or n - prevn > 20:
        start = n
    cl[n] = start
    prevn = n
img_ranges = {}
for n, s in cl.items():
    img_ranges.setdefault(s, []).append(n)
def img_label(s):
    ns = img_ranges[s]
    return f"IMG{min(ns)}-{max(ns)}"
V["group"] = V.gkey.map(lambda k: img_label(cl[k[1]]) if isinstance(k, tuple) else k)

# union duplicates into one group
parent = {}
def find(x):
    while parent.get(x, x) != x:
        x = parent[x]
    return x
for a_name, b_name in DUP_PAIRS:
    ga = V.loc[V.file_name == a_name, "group"].iloc[0]
    gb = V.loc[V.file_name == b_name, "group"].iloc[0]
    ra, rb = find(ga), find(gb)
    if ra != rb:
        parent[rb] = ra
V["group"] = V.group.map(find)
# v1에서 중복 의심으로 묶였던 Untitled 그룹은 자리를 그대로 둔다
V.loc[V.group == "이름Untitled", "group"] = "날짜20250528"
for fn, g in MOVE_GROUP.items():
    V.loc[V.file_name == fn, "group"] = g

# ---------- usage per video ----------
def usage(r):
    if r.verdict == "trash":
        return "안씀(쓰레기)"
    if r.handheld:
        return "안씀(들고찍음)"
    if r.file_name in CAMERA_MOVE:
        return "안씀(카메라 움직임)"
    if r.file_name in MIXED:
        return "성공"
    if r.verdict == "success":
        if r.n_fail > 0:
            return "확인필요(성공인데 실패구간 있음)"
        return "성공" if r.n_move + r.n_top > 0 else "확인필요(성공인데 구간 없음)"
    # fail
    if r.n_fail == 0 or "자발" in r.notes:
        # 스스로 내려옴·실패 전에 끊김: 실패 순간은 없지만 동작 구간은 진짜 등반이라 학습에 쓴다 (v4, 11/04)
        # 메모 '자발'로 실패구간이 찍힌 영상도 같게 본다. 실패구간은 학습에 안 넣는다 (v5)
        return "실패동작만" if r.n_move > 0 else f"안씀(실패구간 없음:{r.no_fail_reason})"
    if not r.fail_after_move:
        return "안씀(실패구간만 있고 동작 구간 없음)"
    # 실패구간이 동작 끝에서 떨어져 있어도 평가 B. 사이 빈 곳은 안 쓰고 조각을 나눈다 (v5, 11/04)
    return "평가B"
V["usage"] = V.apply(usage, axis=1)

# ---------- split success groups ----------
succ = V[V.usage == "성공"]
gsec = succ.groupby("group").use_sec.sum()
total = gsec.sum()
# keep the previous table's assignment for every existing group (guide: existing groups never move)
# 이전 나눔표: v4까지는 v1 표, v5부터는 v4 표 (v4에서 새로 자리 잡은 그룹도 그대로 두려고)
prev = pd.read_csv(prev_table)
prev_map = {}
for _, r in prev.iterrows():
    for tok in str(r.split).split(" / "):
        if re.fullmatch(r"학습검증\d|평가A", tok):
            prev_map[r.group] = tok
missing = [g for g in gsec.index if g not in prev_map]
assert not missing, f"groups not in previous table: {missing}"
testA = [g for g in gsec.index if prev_map[g] == "평가A"]
acc = gsec[testA].sum()
fold_of = {g: int(prev_map[g][-1]) for g in gsec.index if prev_map[g] != "평가A"}
fold_sum = [gsec[[g for g, k in fold_of.items() if k == i]].sum() for i in range(1, 6)]

# 실패동작만 영상은 그룹 자리를 따른다. 이전 표에 없는 새 그룹은 지금 시간이 가장 적은 학습검증 조각에 넣는다 (큰 그룹부터)
extra = V[V.usage == "실패동작만"]
fold_now = {i: fold_sum[i - 1] + extra[extra.group.map(prev_map.get) == f"학습검증{i}"].use_sec.sum() for i in range(1, 6)}
new_place = {}
for g, sec in extra[~extra.group.isin(list(prev_map))].groupby("group").use_sec.sum().sort_values(ascending=False).items():
    k = min(fold_now, key=fold_now.get)
    new_place[g] = f"학습검증{k}"
    fold_now[k] += sec

def split_of(r):
    if r.usage == "성공":
        return "평가A" if r.group in testA else f"학습검증{fold_of[r.group]}"
    if r.usage == "실패동작만":
        return prev_map.get(r.group) or new_place[r.group]
    return r.usage
V["split"] = V.apply(split_of, axis=1)

# ---------- outputs ----------
out = df.merge(V[["video_id", "split"]], on="video_id", how="left")
# 학습검증·평가A 영상 안의 실패구간 행은 학습에 넣지 않는다 (스스로 내려옴, 성공 시도 앞의 실패 시도). 나중에 평가에만 쓸 수 있게 행은 남김
fail_out = (out.seg_type == "fail") & out.split.str.match(r"학습검증\d|평가A")
out.loc[fail_out, "split"] = "학습제외(실패구간)"
rep.append(f"학습제외(실패구간) 행: {int(fail_out.sum())}개 — " + ", ".join(sorted(out.loc[fail_out, 'file_name'].unique())))
out.to_csv(out_csv, index=False, encoding="utf-8-sig")

tbl = (V.groupby("group")
         .agg(n_videos=("video_id", "size"),
              split=("split", lambda s: " / ".join(sorted(set(s)))),
              success_sec=("use_sec", lambda s: round(s[V.loc[s.index, "usage"] == "성공"].sum(), 1)),
              files=("file_name", lambda s: ", ".join(sorted(s))))
         .reset_index()
         .sort_values(["split", "group"]))
tbl.to_csv(out_table, index=False, encoding="utf-8-sig")

rep.append("=== 나눔 결과 (영상 수 / 성공 동작+탑 초) ===")
summ = V.groupby("split").agg(videos=("video_id", "size"), sec=("use_sec", "sum")).reset_index()
rep.append(summ.to_string(index=False))
rep.append(f"\n성공 사용 가능 총 {total:.0f}초, 평가A {acc:.0f}초 ({acc/total*100:.1f}%)")
rep.append("fold 초: " + ", ".join(f"{s:.0f}" for s in fold_sum))
rep.append(f"평가A 그룹: {sorted(testA)}")
rep.append("\n=== 실패동작만 (실패구간 없는 실패 영상의 동작 구간) ===")
rep.append(V[V.usage == "실패동작만"][["file_name", "no_fail_reason", "n_move", "use_sec", "group", "split"]].to_string(index=False))
rep.append(f"새 그룹 자리: {new_place}")
rep.append("fold 초 (실패동작만 포함): " + ", ".join(f"{fold_now[i]:.0f}" for i in range(1, 6)))
rep.append("\n=== 그룹별 (성공 사용 가능 초 큰 순) ===")
order = gsec.sort_values(ascending=False).index
rep.append(pd.DataFrame({"sec": gsec[order].round(0),
                         "n_succ": succ.groupby("group").size()[order],
                         "split": [("평가A" if g in testA else f"학습검증{fold_of[g]}") for g in order]}).to_string())
rep.append("\n=== IMG 묶음 ===")
for s, ns in sorted(img_ranges.items()):
    rep.append(f"IMG{min(ns)}-{max(ns)}: {len(ns)}개 {ns}")
rep.append("\n=== 워커별 남은 영상 ===")
rep.append(V.worker.value_counts().to_string())

with open(out_report, "w", encoding="utf-8") as f:
    f.write("\n".join(rep))

# ---------- one issue table ----------
def short(s):
    return re.sub(r"\(.*\)$", "", s)

iss = []
def add(kind, video, worker, split, problem, todo):
    iss.append((kind, video, worker, split, problem, todo))

for _, r in V.iterrows():
    sp = short(r.split)
    if r.verdict == "success" and r.n_fail > 0 and r.file_name not in MIXED:
        add("판정·구간 오류", r.file_name, r.worker, sp, "성공인데 실패구간이 있음", "판정 확인: 실패면 판정을 실패로, 성공이면 실패구간 지우기")
    if r.verdict == "success" and r.n_move == 0 and r.n_top > 0:
        add("판정·구간 오류", r.file_name, r.worker, sp, "성공인데 동작 구간 없이 탑 구간만 있음", "동작 구간 + 탑 구간으로 나눠 찍기 (지금도 학습엔 씀)")
    if r.verdict == "success" and r.n_top == 0 and not r.handheld:
        add("판정·구간 오류", r.file_name, r.worker, sp, "성공인데 탑 구간이 없음", "탑 구간 찍기 (지금은 동작 구간만 씀)")
    if r.verdict == "fail" and r.n_move + r.n_top + r.n_fail == 0 and r.no_fail_reason is None:
        add("판정·구간 오류", r.file_name, r.worker, sp, "실패인데 구간도 실패 사유도 없음", "구간을 찍거나 실패 사유 고르기")

for a_name, b_name in DUP_PAIRS:
    a = V[V.file_name == a_name].iloc[0]
    b = V[V.file_name == b_name].iloc[0]
    add("중복 의심", f"{a_name} ↔ {b_name}", f"{a.worker} / {b.worker}", f"{short(a.split)} / {short(b.split)}",
        f"총 프레임 수({a.total_frames})·fps가 똑같은데 판정이 다름 ({a.verdict} / {b.verdict}{', 들고찍음' if b.handheld else ''})",
        "같은 영상인지 보기. 같으면 판정 하나로 맞추고 하나 지우기")

# v5: 확인목록(11/04)에서 답한 것(정해야 할 것, 실패 시점, 탑 앞 빈 구간, 그룹 가정)은 다시 묻지 않는다

lines = ["| # | 종류 | 영상 | 라벨러 | 지금 split | 문제 | 할 일 |", "| --- | --- | --- | --- | --- | --- | --- |"]
for i, (k, v, w, s, p, t) in enumerate(iss, 1):
    lines.append(f"| {i} | {k} | `{v}` | {w} | {s} | {p} | {t} |" if k != "그룹 가정" else f"| {i} | {k} | {v} | {w} | {s} | {p} | {t} |")
with open(out_issues, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
