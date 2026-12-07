"""Manual labelling kit for the v2 judge gate: every real single-limb move with a known target hold.

Reads the current stance corpus (scripts/stance_corpus.py, so only static/registered bundles), judges
each move with judge_v2 (start / during / after, as the 10/21 gate), and writes to --out:
  frames/move_NNN.jpg  before / moving / after panels resampled into reference (frame 0) px, so the
                       holds and limb points of the bundle line up even when the camera was registered;
  gate_labels.csv      pipeline guesses + empty true_* columns;  moves.json;  label.html (local form).

Example: python scripts/gate_label_kit.py --out data/synth/gate_labels_v2
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from climbexp.camera import homography_lookup, into_reference  # noqa: E402
from climbexp.io_video import iter_frames  # noqa: E402
from climbexp.statics import TYPES, HoldType  # noqa: E402
from climbexp.synth import BODY_TYPES, LIMBS, judge_v2  # noqa: E402
from eval_real import real_rows  # noqa: E402

COL = {"LH": (60, 60, 255), "RH": (255, 120, 40), "LF": (0, 170, 255), "RF": (60, 200, 60)}
# Floor: push straight up with rubber-on-mat friction. Valid for vertical walls only (axis is wall-up).
TYPES["floor"] = HoldType("floor", (0, 0, 1), 40, 40, None, feet_only=True)


def verdict(row, mv, floor_v: float, hold_kind: dict | None = None) -> str:
    """judge_v2 for the standard body: holds as jugs unless hold_kind maps a hold id to a type, a foot off any hold smears or stands on the mat."""
    hk = hold_kind or {}
    pts = [(getattr(row, f"{l}_u"), getattr(row, f"{l}_v")) for l in LIMBS] + [(row.T_u, row.T_v)]
    kinds = [("floor" if v < floor_v + 0.05 else "smear") if l[1] == "F" and mv[f"{l}_from"] == "none" else hk.get(mv[f"{l}_from"], "jug")
             for l, (u, v) in zip(LIMBS, pts)]
    wall = {"overhang": 0.0, "uv": np.array(pts), "kind": np.array(kinds + [hk.get(mv[f"{row.limb}_to"], "jug")]), "rot": np.zeros(5)}
    st = {l: i for i, l in enumerate(LIMBS)}
    res = [judge_v2(BODY_TYPES["standard"], wall, s) for s in (st, {**st, row.limb: None}, {**st, row.limb: 4})]
    bad = [f"{s}:{x['fail']}" for s, x in zip(("start", "during", "after"), res) if not x["ok"]]
    return ", ".join(bad) or "PASS"


def source_video(meta: dict) -> Path:
    src = Path(meta["source_path"])
    if src.exists():
        return src
    found = sorted((ROOT / "videos").rglob(src.name))
    if not found:
        raise FileNotFoundError(src)
    return found[0]


def draw(image, holds, target, stance, focus, title):
    img = image.copy()
    for h in holds:  # every hold with its ID, so the labeller can name the one actually used
        if h.get("polygon_px"):
            cv2.polylines(img, [np.array(h["polygon_px"], np.int32)], True, (200, 200, 200), 1)
        cx, cy = map(int, h["center_px"])
        cv2.putText(img, h["hold_id"], (cx - 12, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(img, h["hold_id"], (cx - 12, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    byid = {h["hold_id"]: h for h in holds}
    if target in byid and byid[target].get("polygon_px"):
        cv2.polylines(img, [np.array(byid[target]["polygon_px"], np.int32)], True, (0, 255, 255), 3)
    if stance is not None:  # pipeline limb positions on the stance panels
        for l in LIMBS:
            if np.isfinite(stance[f"{l}_x_px"]):
                x, y = int(stance[f"{l}_x_px"]), int(stance[f"{l}_y_px"])
                cv2.circle(img, (x, y), 11, COL[l], -1)
                cv2.putText(img, l, (x + 12, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COL[l], 2)
    (x0, y0), (x1, y1) = focus
    crop = img[y0:y1, x0:x1]
    crop = cv2.resize(crop, (int(crop.shape[1] * 620 / crop.shape[0]), 620))
    bar = np.full((44, crop.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, title, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return np.vstack([bar, crop])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, default=ROOT / "data/processed/_corpus")
    ap.add_argument("--out", type=Path, default=ROOT / "data/synth/gate_labels_v2")
    ap.add_argument("--height", type=float, default=1.72, help="assumed climber height (m) for px -> m")
    a = ap.parse_args()
    processed = a.corpus.parent
    (a.out / "frames").mkdir(parents=True, exist_ok=True)
    single = pd.read_csv(a.corpus / "moves.csv").query("n_changed == 1").reset_index(drop=True)
    stances = pd.read_csv(a.corpus / "stances.csv").set_index(["video_id", "stance_id"])
    stature = pd.read_csv(a.corpus / "corpus_summary.csv").set_index("video_id").stature_px
    cand = real_rows(a.corpus, processed, a.height)
    targets = cand[cand.is_target]

    items = []
    for row in targets.itertuples():
        mv = single.iloc[row.move]
        holds = json.loads((processed / mv.video_id / "holds.json").read_text(encoding="utf-8"))
        floor_v = min(-h["center_px"][1] * a.height / stature[mv.video_id] for h in holds)
        s0, s1 = stances.loc[(mv.video_id, mv.from_stance)], stances.loc[(mv.video_id, mv.to_stance)]
        items.append({"move": int(row.move), "video": mv.video_id, "limb": row.limb, "target": mv[f"{row.limb}_to"],
                      "frames": [int((s0.start_frame + s0.end_frame) // 2), int((s0.end_frame + s1.start_frame) // 2),
                                 int((s1.start_frame + s1.end_frame) // 2)],
                      "times": [round(s0.start_ms / 1000, 1), round(s0.end_ms / 1000, 1), round(s1.start_ms / 1000, 1), round(s1.end_ms / 1000, 1)],
                      "stances": (s0, s1), "holds": holds, "v2": verdict(row, mv, floor_v)})
        print(f"move {row.move} {mv.video_id} {row.limb}: {items[-1]['v2']}", flush=True)

    frames = {}
    for vid in sorted({it["video"] for it in items}):
        want = {f for it in items if it["video"] == vid for f in it["frames"]}
        meta = json.loads((processed / vid / "meta.json").read_text(encoding="utf-8"))
        to_reference = homography_lookup(pd.read_parquet(processed / vid / "camera.parquet"))
        for fr in iter_frames(source_video(meta)):
            if fr.frame_idx in want:  # holds and stance points are in reference px: bring the frame there too
                frames[(vid, fr.frame_idx)] = into_reference(fr.image, to_reference(fr.frame_idx))
                want.discard(fr.frame_idx)
                if not want:
                    break

    for it in items:
        s0, s1 = it["stances"]
        byid = {h["hold_id"]: h for h in it["holds"]}
        xs = [s[f"{l}_x_px"] for s in (s0, s1) for l in LIMBS if np.isfinite(s[f"{l}_x_px"])]
        ys = [s[f"{l}_y_px"] for s in (s0, s1) for l in LIMBS if np.isfinite(s[f"{l}_y_px"])]
        if it["target"] in byid:
            xs.append(byid[it["target"]]["center_px"][0]); ys.append(byid[it["target"]]["center_px"][1])
        h, w = frames[(it["video"], it["frames"][0])].shape[:2]
        m = 260
        focus = ((int(max(min(xs) - m, 0)), int(max(min(ys) - m, 0))), (int(min(max(xs) + m, w)), int(min(max(ys) + m, h))))
        t = it["times"]
        panels = [draw(frames[(it["video"], f)], it["holds"], it["target"], s, focus, title)
                  for f, s, title in zip(it["frames"], (s0, None, s1), (f"BEFORE {t[0]}-{t[1]}s", "MOVING", f"AFTER {t[2]}-{t[3]}s"))]
        gap = np.full((panels[0].shape[0], 8, 3), 255, np.uint8)
        out = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
        (a.out / "frames" / f"move_{it['move']:03d}.jpg").write_bytes(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())

    rows = [{"move": it["move"], "video": it["video"], "time_s": f"{it['times'][0]}-{it['times'][3]}", "moved_limb": it["limb"],
             "pipeline_target": it["target"], **{f"pipe_before_{l}": it["stances"][0][f"{l}_hold"] for l in LIMBS},
             **{f"pipe_after_{l}": it["stances"][1][f"{l}_hold"] for l in LIMBS}, "v2_verdict": it["v2"]} for it in items]
    label_cols = ["true_before_LH", "true_before_RH", "true_before_LF", "true_before_RF", "true_moved_limb", "true_target",
                  "body_contact", "phase", "pose_error", "notes"]
    pd.DataFrame(rows).assign(**{c: "" for c in label_cols}).to_csv(a.out / "gate_labels.csv", index=False, encoding="utf-8-sig")
    (a.out / "moves.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (a.out / "label.html").write_text(HTML.replace("__MOVES__", json.dumps(rows, ensure_ascii=False)).replace("__N__", str(len(rows))),
                                      encoding="utf-8")
    n_pass = sum(r["v2_verdict"] == "PASS" for r in rows)
    print(f"wrote {len(rows)} moves to {a.out}; v2 pass {n_pass}/{len(rows)}")


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>게이트 무브 판독</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#dcdcd8;--acc:#2d6cdf;--done:#2e8b57}
@media (prefers-color-scheme: dark){:root{--bg:#161618;--card:#202024;--ink:#ececee;--mute:#a0a0a8;--line:#36363c;--acc:#6f9cff;--done:#5cc28a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,"Malgun Gothic",sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header h1{font-size:16px;margin:0}#progress{color:var(--mute)}button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink);cursor:pointer}
button.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
#nav{display:flex;gap:4px;flex-wrap:wrap}#nav a{padding:2px 6px;border:1px solid var(--line);border-radius:4px;color:var(--ink);text-decoration:none;font-size:12px}#nav a.done{border-color:var(--done);color:var(--done)}
main{max-width:1680px;margin:0 auto;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;margin-bottom:20px;padding:14px}
.card h2{font-size:15px;margin:0 0 8px}.meta{color:var(--mute);font-size:13px;margin-bottom:8px}
.card img{width:100%;height:auto;border-radius:6px;display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px;margin-top:12px}
label{display:flex;flex-direction:column;gap:3px;font-size:13px;color:var(--mute)}
input,select,textarea{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px}
textarea{min-height:38px}.pipe{font-size:12px;color:var(--mute)}
details{margin-bottom:12px}summary{cursor:pointer;font-weight:600}
</style></head><body>
<header><h1>게이트 무브 판독 (__N__개)</h1><span id="progress"></span>
<button class="primary" id="export">CSV로 내보내기</button><nav id="nav"></nav></header>
<main>
<details open><summary>판독 방법</summary>
<ul>
<li>그림은 왼쪽부터 <b>이동 전</b>, <b>이동 중</b>, <b>이동 후</b> 자세 구간입니다. 카메라가 흔들린 영상은 0번 프레임 구도로 맞춰 그렸으므로 가장자리가 검게 비거나 휘어 보일 수 있습니다.</li>
<li>점은 파이프라인이 추정한 손발 위치(LH 빨강, RH 파랑, LF 주황, RF 초록), 흰 글자는 홀드 ID, 노란 윤곽은 파이프라인이 고른 목표 홀드입니다.</li>
<li>손발 칸에는 <b>실제로</b> 닿아 있는 홀드 ID를 적습니다. 홀드가 아니면 <code>air</code>(공중), <code>wall</code>(벽면 스미어), <code>mat</code>(매트), 가려져 모르면 <code>?</code>. 기본값은 파이프라인 값입니다.</li>
<li>좌우는 <b>등반자 본인 기준</b>입니다. 카메라를 보고 있으면 화면 좌우와 반대입니다.</li>
<li>입력은 이 브라우저에 자동 저장됩니다. 끝나면 <b>CSV로 내보내기</b>를 눌러 <code>gate_labels_filled.csv</code>를 같은 폴더에 두세요.</li>
</ul></details>
<div id="cards"></div></main>
<script>
const MOVES = __MOVES__;
const LIMBS = ["LH","RH","LF","RF"];
const KEY = "gate_labels_v2";  // move numbers changed with the rebuilt corpus: do not reuse v1 answers
let store = {};
try { store = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { store = {}; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(store)); } catch (e) {} };
const SEL = {
  true_moved_limb: ["", "LH", "RH", "LF", "RF", "여러 개", "없음"],
  body_contact: ["", "없음", "엉덩이/허벅지가 볼륨에", "무릎", "몸통/등이 벽이나 볼륨에", "기타"],
  phase: ["", "등반 중", "출발 전 (발이 매트)", "완등 후 / 내려오는 중", "판단 불가"],
  pose_error: ["", "없음", "손발 위치 틀림", "좌우 바뀜", "홀드 배정 틀림", "여러 개"]
};
const NAMES = {true_moved_limb: "실제로 옮긴 손발", body_contact: "손발 말고 몸 접촉", phase: "단계", pose_error: "파이프라인 오류"};
// answers keyed by video + time + limb, not the move number, which shifts whenever the corpus is rebuilt
const uid = m => `${m.video}|${m.time_s}|${m.moved_limb}`;
function val(m, k, dflt) { const s = store[uid(m)] || {}; return s[k] !== undefined ? s[k] : dflt; }
function done(m) { const s = store[uid(m)] || {}; return ["true_moved_limb","body_contact","phase","pose_error"].every(k => s[k]); }
function set(m, k, v) { (store[uid(m)] = store[uid(m)] || {})[k] = v; save(); refresh(); }
function esc(s) { return String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
function card(m) {
  const before = LIMBS.map(l => `<label>이동 전 ${l} 실제 홀드<input data-k="true_before_${l}" value="${esc(val(m, "true_before_"+l, m["pipe_before_"+l]))}"><span class="pipe">파이프라인: ${esc(m["pipe_before_"+l])}</span></label>`).join("");
  const sels = Object.keys(SEL).map(k => `<label>${NAMES[k]}<select data-k="${k}">${SEL[k].map(o => `<option ${val(m,k,"")===o?"selected":""}>${o}</option>`).join("")}</select></label>`).join("");
  return `<section class="card" id="m${m.move}"><h2>#${m.move} &nbsp;${esc(m.video)} &nbsp;${esc(m.time_s)}s</h2>
  <div class="meta">파이프라인: <b>${m.moved_limb}</b> → <b>${esc(m.pipeline_target)}</b> &nbsp;|&nbsp; 이동 후 손발 ${LIMBS.map(l => l+"="+esc(m["pipe_after_"+l])).join(", ")} &nbsp;|&nbsp; v2 판정: ${esc(m.v2_verdict)}</div>
  <img loading="lazy" src="frames/move_${String(m.move).padStart(3,"0")}.jpg" alt="move ${m.move} frames">
  <div class="grid">${before}${sels}
  <label>실제 목표 홀드<input data-k="true_target" value="${esc(val(m, "true_target", m.pipeline_target))}"></label>
  <label style="grid-column:1/-1">메모<textarea data-k="notes">${esc(val(m, "notes", ""))}</textarea></label></div></section>`;
}
function refresh() {
  const n = MOVES.filter(done).length;
  document.getElementById("progress").textContent = `완료 ${n} / ${MOVES.length}`;
  document.getElementById("nav").innerHTML = MOVES.map(m => `<a href="#m${m.move}" class="${done(m)?"done":""}">${m.move}</a>`).join("");
}
document.getElementById("cards").innerHTML = MOVES.map(card).join("");
document.querySelectorAll(".card").forEach((el, i) => {
  el.querySelectorAll("[data-k]").forEach(inp => inp.addEventListener("change", e => set(MOVES[i], inp.dataset.k, inp.value)));
});
refresh();
document.getElementById("export").addEventListener("click", () => {
  const cols = Object.keys(MOVES[0]).concat(LIMBS.map(l => "true_before_"+l), ["true_moved_limb","true_target","body_contact","phase","pose_error","notes"]);
  const q = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const rows = MOVES.map(m => cols.map(c => q(c.startsWith("true_before_") ? val(m, c, m["pipe_before_"+c.slice(12)]) :
                                         c === "true_target" ? val(m, c, m.pipeline_target) : (c in m ? m[c] : val(m, c, "")))).join(","));
  const blob = new Blob(["﻿" + [cols.join(",")].concat(rows).join("\n")], {type: "text/csv"});
  const a = Object.assign(document.createElement("a"), {href: URL.createObjectURL(blob), download: "gate_labels_filled.csv"});
  a.click(); URL.revokeObjectURL(a.href);
});
</script></body></html>"""


if __name__ == "__main__":
    main()
