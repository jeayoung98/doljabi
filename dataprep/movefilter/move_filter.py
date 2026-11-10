"""Filter auto-segmented moves to those inside human 'move' segments; write keep list + 50-sample review sheet.

usage: python move_filter.py <동작 시퀀스.xlsx> <영상_라벨링.xlsx> <out_dir> <dir of xlsx_dump.py>
"""
import csv
import os
import random
import sys
from collections import Counter

sys.path.insert(0, sys.argv[4])
from xlsx_dump import load  # noqa: E402

SIDE_WORDS = ("측면", "옆에서 찍", "정면은 아닌")
OTHER_PERSON_WORDS = ("다른 사람", "다른사람", "옆에 사람", "사람 지나", "사람도 계속")
DROP_FLAGS = ("짧음", "포즈 놓침", "포즈 못 찾음")
TOL = 1  # frame tolerance at segment edges


def table(rows):
    head = rows[0]
    return [dict(zip(head, r + [""] * (len(head) - len(r)))) for r in rows[1:]]


def f(x):
    return float(x) if x not in ("", None) else None


def mmss(frame, fps):
    s = frame / fps
    return f"{int(s // 60)}:{s % 60:05.2f}"


seq = table(dict(load(sys.argv[1]))["전체"])
lab = table(dict(load(sys.argv[2]))["전체"])
out_dir = sys.argv[3]
os.makedirs(out_dir, exist_ok=True)

# per-video facts from human labeling
vid_notes, vid_handheld, vid_trash, vid_dup, segs = {}, set(), set(), set(), {}
for r in lab:
    v = r["video_id"]
    vid_notes.setdefault(v, []).append(r["note"])
    if r["handheld"] in ("1", "1.0"):
        vid_handheld.add(v)
    if r["verdict"] == "trash":
        vid_trash.add(v)
    if r["duplicate_of"]:
        vid_dup.add(v)
    if r["seg_type"] == "move" and f(r["start_frame"]) is not None:
        segs.setdefault(v, []).append((f(r["start_frame"]), f(r["end_frame"]), r["seg_id"], r["verdict"], r["clip_name"]))

reasons = Counter()
keep = []
for r in seq:
    v = r["video_id"]
    notes = " ".join(vid_notes.get(v, []))
    a, b = f(r["from_frame"]), f(r["to_frame"])
    seg = None if a is None or b is None else next(
        (s for s in segs.get(v, []) if s[1] is not None and s[0] - TOL <= a and b <= s[1] + TOL), None)
    if a is None or b is None:
        why = "프레임 없음"
    elif v not in vid_notes:
        why = "라벨링 없는 영상"
    elif v in vid_trash or v in vid_dup:
        why = "trash·중복 영상"
    elif v in vid_handheld:
        why = "손에 들고 찍음"
    elif any(w in notes for w in SIDE_WORDS):
        why = "측면 촬영"
    elif seg is None:
        why = "사람 move 구간 밖"
    elif not r["moved"]:
        why = "움직인 손발 없음"
    elif any(fl in r["flag"] for fl in DROP_FLAGS):
        why = "flag(짧음·포즈 놓침)"
    else:
        why = ""
    reasons[why or "남김"] += 1
    if why:
        continue
    fps = f(r["fps"]) or 30.0
    nlimb = sum(int(f(r[k]) or 0) for k in ("lh", "rh", "lf", "rf"))
    keep.append({
        "row_id": r["row_id"], "video_id": v, "file_name": r["file_name"], "seg_id": seg[2],
        "verdict": seg[3], "clip_name": seg[4], "seg_start": int(seg[0]), "move_no": int(f(r["move_no"])),
        "from_frame": int(a), "to_frame": int(b), "n_frames": int(f(r["n_frames"])),
        "from_time": mmss(a, fps), "to_time": mmss(b, fps), "fps": fps,
        "moved": r["moved"], "n_limbs": nlimb, "limbs3plus": int(nlimb >= 3),
        "other_person": int(any(w in notes for w in OTHER_PERSON_WORDS)),
        "end_type": r["end_type"], "drive_id": r["drive_id"],
    })

cols = list(keep[0])
with open(os.path.join(out_dir, "moves_kept.csv"), "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, cols)
    w.writeheader()
    w.writerows(keep)

# 50-sample review sheet: fixed seed, at most 3 per video so one video does not dominate
rng = random.Random(20261103)
pool = keep[:]
rng.shuffle(pool)
per_vid, sample = Counter(), []
for r in pool:
    if per_vid[r["video_id"]] < 3:
        sample.append(r)
        per_vid[r["video_id"]] += 1
    if len(sample) == 50:
        break
sample.sort(key=lambda r: (r["video_id"], r["move_no"]))
review_cols = ["row_id", "file_name", "clip_name", "from_time", "to_time", "from_frame", "to_frame", "moved",
               "drive_id", "경계 맞음(O/X)", "움직인 손발 맞음(O/X)", "실제 움직인 손발", "오류 유형", "메모"]
with open(os.path.join(out_dir, "review_50.csv"), "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, review_cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(sample)

summary = [f"입력 동작 {len(seq)}개 -> 남김 {len(keep)}개", "제외 사유:"]
summary += [f"  {k}: {n}" for k, n in reasons.most_common()]
summary.append(f"남은 영상 {len({r['video_id'] for r in keep})}개")
summary.append(f"남은 동작의 손발 수: {sorted(Counter(r['n_limbs'] for r in keep).items())}")
summary.append(f"다른 사람 메모가 있는 영상의 동작: {sum(r['other_person'] for r in keep)}")
summary.append(f"verdict: {Counter(r['verdict'] for r in keep).most_common()}")
summary.append(f"검수 표본 {len(sample)}개, 영상 {len(per_vid)}개")
open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8").write("\n".join(summary))

# self-check
assert all(r["n_limbs"] >= 1 for r in keep)
assert len({r["row_id"] for r in sample}) == len(sample) <= 50
assert all(per_vid[v] <= 3 for v in per_vid)
assert len(keep) == reasons["남김"]
