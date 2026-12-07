"""Manual labelling kit for the v2 judge gate: every real single-limb move with a known target hold.

Reads the current stance corpus (scripts/stance_corpus.py, so only static/registered bundles), judges
each move with judge_v2 (start / during / after, as the 10/21 gate), and writes to --out:
  frames/move_NNN_{before,moving,after}.jpg  plain crops around the climber, resampled into reference
                       (frame 0) px so the holds and limb points of the bundle line up even when the camera
                       was registered. Without the original video the QA overlay is used (annotations baked in).
  gate_labels.csv      pipeline guesses + empty true_* columns;  moves.json;
  label.html           click-to-label page: hold outlines, IDs and limb points are drawn by the page.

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
PHASES = ("before", "moving", "after")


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
    """Annotated crop (used by vlm_probe's kit; the label page draws its own annotations)."""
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


def hold_outline(h: dict) -> list:
    if h.get("polygon_px"):
        return h["polygon_px"]
    x0, y0, x1, y1 = h["bbox_px"]
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def view(it: dict, focus, source: str) -> dict:
    """What the label page draws, in crop px: hold outlines and the pipeline's limb points."""
    (x0, y0), (x1, y1) = focus
    holds = []
    for h in it["holds"]:
        cx, cy = h["center_px"]
        if x0 <= cx < x1 and y0 <= cy < y1:
            holds.append({"id": h["hold_id"], "pts": [[round(x - x0), round(y - y0)] for x, y in hold_outline(h)]})
    pts = {}
    for name, s in zip(("before", "after"), it["stances"]):
        pts[name] = {l: ([round(s[f"{l}_x_px"] - x0), round(s[f"{l}_y_px"] - y0)] if np.isfinite(s[f"{l}_x_px"]) else None) for l in LIMBS}
    return {"w": x1 - x0, "h": y1 - y0, "holds": holds, "pts": pts, "source": source}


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

    frames, sources = {}, {}
    for vid in sorted({it["video"] for it in items}):
        want = {f for it in items if it["video"] == vid for f in it["frames"]}
        meta = json.loads((processed / vid / "meta.json").read_text(encoding="utf-8"))
        to_reference = homography_lookup(pd.read_parquet(processed / vid / "camera.parquet"))
        try:
            video, sources[vid] = source_video(meta), "original"
        except FileNotFoundError:  # no original: the QA overlay has every frame (already annotated, downscaled)
            video, sources[vid] = processed / vid / "qa/overlay.mp4", "overlay"
            print(f"{vid}: original video missing, using qa/overlay.mp4", flush=True)
        for fr in iter_frames(video):
            if fr.frame_idx in want:  # holds and stance points are in reference px: bring the frame there too
                img = cv2.resize(fr.image, (meta["width"], meta["height"]), interpolation=cv2.INTER_CUBIC) \
                    if sources[vid] == "overlay" else fr.image
                frames[(vid, fr.frame_idx)] = into_reference(img, to_reference(fr.frame_idx))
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
        (x0, y0), (x1, y1) = focus
        for name, f in zip(PHASES, it["frames"]):
            crop = frames[(it["video"], f)][y0:y1, x0:x1]
            (a.out / "frames" / f"move_{it['move']:03d}_{name}.jpg").write_bytes(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        it["view"] = view(it, focus, sources[it["video"]])

    rows = [{"move": it["move"], "video": it["video"], "time_s": f"{it['times'][0]}-{it['times'][3]}", "moved_limb": it["limb"],
             "pipeline_target": it["target"], **{f"pipe_before_{l}": it["stances"][0][f"{l}_hold"] for l in LIMBS},
             **{f"pipe_after_{l}": it["stances"][1][f"{l}_hold"] for l in LIMBS}, "v2_verdict": it["v2"]} for it in items]
    label_cols = ["true_before_LH", "true_before_RH", "true_before_LF", "true_before_RF", "true_moved_limb", "true_target",
                  "body_contact", "phase", "pose_error", "notes"]
    pd.DataFrame(rows).assign(**{c: "" for c in label_cols}).to_csv(a.out / "gate_labels.csv", index=False, encoding="utf-8-sig")
    (a.out / "moves.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    page = [{**r, "times": it["times"], "view": it["view"]} for r, it in zip(rows, items)]
    (a.out / "label.html").write_text(HTML.replace("__MOVES__", json.dumps(page, ensure_ascii=False)), encoding="utf-8")
    n_pass = sum(r["v2_verdict"] == "PASS" for r in rows)
    print(f"wrote {len(rows)} moves to {a.out}; v2 pass {n_pass}/{len(rows)}")


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>무브 판독</title>
<style>
:root{--bg:#f4f4f2;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#d8d8d4;--acc:#2d6cdf;--done:#2e8b57;--warn:#c9821b}
@media (prefers-color-scheme: dark){:root{--bg:#141416;--card:#1f1f23;--ink:#ececee;--mute:#9a9aa2;--line:#34343a;--acc:#6f9cff;--done:#5cc28a;--warn:#e0a548}}
*{box-sizing:border-box}html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,"Malgun Gothic",sans-serif;display:flex;flex-direction:column}
header{display:flex;gap:10px;align-items:center;padding:8px 14px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:15px;margin:0}#progress{color:var(--mute)}
button{font:inherit;padding:5px 11px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink);cursor:pointer}
button:hover{border-color:var(--acc)}button.primary{background:var(--acc);border-color:var(--acc);color:#fff}
button.on{background:var(--acc);border-color:var(--acc);color:#fff}
.spacer{flex:1}
#info{padding:6px 14px;color:var(--mute);font-size:13px}#info b{color:var(--ink)}
.layout{flex:1;display:grid;grid-template-columns:1fr 1fr 340px;gap:10px;padding:0 14px 14px;min-height:0}
.panel{display:flex;flex-direction:column;min-height:0}
.panel h2{font-size:13px;margin:0 0 4px;color:var(--mute);font-weight:600}.panel h2 b{color:var(--ink)}
.stage{position:relative;flex:1;min-height:0;display:flex;align-items:flex-start;justify-content:center;overflow:hidden;border-radius:6px}
.frame{position:relative;max-height:100%;max-width:100%;transform-origin:0 0}
.frame img{display:block;max-width:100%;max-height:calc(100vh - 140px);user-select:none;-webkit-user-drag:none}
.frame svg{position:absolute;inset:0;width:100%;height:100%}
.hold{fill:transparent;stroke:rgba(255,255,255,.3);stroke-width:1.5;vector-effect:non-scaling-stroke;cursor:pointer}
.hold:hover{stroke:#fff;stroke-width:3;fill:rgba(255,255,255,.22)}
.hov{font:700 15px system-ui;fill:#fff;paint-order:stroke;stroke:#000;stroke-width:4px;pointer-events:none}
.bare .hold:not(.picked){stroke:transparent}.bare .ptxt,.bare .pipe{display:none}
.hid{font:600 13px system-ui;fill:#fff;paint-order:stroke;stroke:#000;stroke-width:3px;pointer-events:none}
.tag{font:700 15px system-ui;paint-order:stroke;stroke:#000;stroke-width:4px;pointer-events:none}
.pipe{fill:none;stroke-width:2.5;stroke-dasharray:4 3;vector-effect:non-scaling-stroke;pointer-events:none}
aside{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;overflow:auto;display:flex;flex-direction:column;gap:12px}
table{border-collapse:collapse;width:100%}th,td{text-align:center;padding:2px}th{font-size:12px;color:var(--mute);font-weight:600}
td button{width:100%;padding:7px 2px;font-weight:600;font-size:13px}
td button.active{outline:3px solid var(--acc);outline-offset:-1px}
td button.empty{border-style:dashed;color:var(--warn)}
.sec{font-size:12px;color:var(--mute);margin-bottom:4px}
.row{display:flex;gap:5px;flex-wrap:wrap}.row button{padding:4px 9px;font-size:13px}
#derived{font-size:14px;padding:8px;border-radius:6px;background:var(--bg)}
textarea{width:100%;font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px;min-height:44px}
.keys{font-size:12px;color:var(--mute)}kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 4px;font-size:11px}
#nav{display:none;position:fixed;top:46px;left:14px;right:14px;max-height:50vh;overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;z-index:5;flex-wrap:wrap;gap:4px}
#nav.open{display:flex}#nav a{padding:2px 7px;border:1px solid var(--line);border-radius:4px;color:var(--ink);text-decoration:none;font-size:12px;cursor:pointer}
#nav a.done{border-color:var(--done);color:var(--done)}#nav a.cur{background:var(--acc);color:#fff;border-color:var(--acc)}
#modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.8);z-index:9;align-items:center;justify-content:center;cursor:zoom-out}
#modal.open{display:flex}#modal img{max-width:95vw;max-height:92vh}
.thumb{width:100%;border-radius:6px;cursor:zoom-in;display:block}
.note{font-size:12px;color:var(--warn)}
@media (max-width:1100px){.layout{grid-template-columns:1fr}.frame img{max-height:none}}
</style></head><body>
<header><h1>무브 판독</h1><span id="progress"></span>
<button id="prev">← 이전</button><button id="next">다음 →</button><button id="list">목록</button>
<span class="spacer"></span>
<button id="ids">번호 보기 <kbd>I</kbd></button><button id="bare">표시 숨기기 <kbd>H</kbd></button>
<button class="primary" id="export">CSV로 내보내기</button></header>
<nav id="nav"></nav>
<div id="info"></div>
<div class="layout">
  <div class="panel"><h2><b>이동 전</b> <span id="t0"></span></h2><div class="stage"><div class="frame" id="f_before"></div></div></div>
  <div class="panel"><h2><b>이동 후</b> <span id="t1"></span></h2><div class="stage"><div class="frame" id="f_after"></div></div></div>
  <aside>
    <div><div class="sec">손발이 실제로 닿은 홀드 — 칸을 고르고 사진에서 홀드를 클릭</div>
      <table><tr><th></th><th>왼손 LH</th><th>오른손 RH</th><th>왼발 LF</th><th>오른발 RF</th></tr>
      <tr><th>전</th><td></td><td></td><td></td><td></td></tr><tr><th>후</th><td></td><td></td><td></td><td></td></tr></table></div>
    <div><div class="sec">홀드가 아닐 때 (선택한 칸에 적용)</div><div class="row" id="off"></div></div>
    <div id="derived"></div>
    <div><div class="sec">이동 중</div><img class="thumb" id="moving" alt="이동 중"></div>
    <div><div class="sec">손발 말고 몸이 닿음</div><div class="row" data-f="body_contact"></div></div>
    <div><div class="sec">단계</div><div class="row" data-f="phase"></div></div>
    <div><div class="sec">파이프라인 오류</div><div class="row" data-f="pose_error"></div></div>
    <div><div class="sec">메모</div><textarea id="notes"></textarea></div>
    <button class="primary" id="save" style="padding:10px">저장하고 다음 <kbd>Enter</kbd></button>
    <div class="keys">사진: 휠 = 확대, 드래그 = 이동, 더블클릭 = 원래대로<br><kbd>1</kbd>~<kbd>4</kbd> 전 LH·RH·LF·RF, <kbd>5</kbd>~<kbd>8</kbd> 후 · <kbd>A</kbd> 공중 <kbd>W</kbd> 벽 <kbd>M</kbd> 매트 <kbd>X</kbd> 안 보임 <kbd>R</kbd> 파이프라인 값 · <kbd>←</kbd><kbd>→</kbd> 무브 이동 · <kbd>V</kbd> 이동 중 크게<br>
      좌우는 <b>등반자 본인</b> 기준. 점선 원 = 파이프라인이 추정한 손발 위치.</div>
  </aside>
</div>
<div id="modal"><img alt=""></div>
<script>
const MOVES = __MOVES__;
const LIMBS = ["LH","RH","LF","RF"], PH = ["before","after"];
const COLOR = {LH:"#ff4d4d", RH:"#3d8bff", LF:"#ffa31a", RF:"#3ccf5a"};
const OFF = {air:"공중", wall:"벽 스미어", mat:"매트", "?":"안 보임"};
const CHIPS = {body_contact:["없음","엉덩이/허벅지가 볼륨에","무릎","몸통/등이 벽이나 볼륨에","기타"],
  phase:["등반 중","출발 전 (발이 매트)","완등 후 / 내려오는 중","판단 불가"],
  pose_error:["없음","손발 위치 틀림","좌우 바뀜","홀드 배정 틀림","여러 개"]};
const KEY = "gate_labels_v3";
let store = {}; try { store = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const persist = () => { try { localStorage.setItem(KEY, JSON.stringify(store)); } catch (e) {} };
const uid = m => `${m.video}|${m.time_s}|${m.moved_limb}`;
const pipeVal = v => (v === "none" || v === "unknown" || v == null) ? "" : v;
function rec(m) {
  const k = uid(m);
  if (!store[k]) store[k] = {before: Object.fromEntries(LIMBS.map(l => [l, pipeVal(m["pipe_before_"+l])])),
    after: Object.fromEntries(LIMBS.map(l => [l, pipeVal(m["pipe_after_"+l])])),
    body_contact: "없음", phase: "등반 중", pose_error: "없음", notes: "", saved: false};
  return store[k];
}
const filled = r => PH.every(p => LIMBS.every(l => r[p][l]));
function derive(r) {
  const ch = LIMBS.filter(l => r.before[l] && r.after[l] && r.before[l] !== r.after[l]);
  return {limb: ch.length === 0 ? "없음" : ch.length === 1 ? ch[0] : "여러 개", target: ch.length === 1 ? r.after[ch[0]] : ""};
}
let cur = 0, act = {p: "before", l: "LH"}, showIds = false, bare = false;
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const pad = n => String(n).padStart(3, "0");

function drawFrame(p) {
  const m = MOVES[cur], v = m.view, r = rec(m), box = $("#f_"+p);
  const owner = {}; LIMBS.forEach(l => { if (r[p][l]) (owner[r[p][l]] = owner[r[p][l]] || []).push(l); });
  const cen = pts => [pts.reduce((s, q) => s + q[0], 0) / pts.length, pts.reduce((s, q) => s + q[1], 0) / pts.length];
  let svg = "";
  for (const h of v.holds) {
    const who = owner[h.id], c = who ? COLOR[who[0]] : null;
    const style = c ? `style="stroke:${c};stroke-width:3.5;fill:${c}33"` : "";
    svg += `<polygon class="hold${c ? " picked" : ""}" data-id="${esc(h.id)}" points="${h.pts.map(q => q.join(",")).join(" ")}" ${style}><title>${esc(h.id)}</title></polygon>`;
  }
  for (const h of v.holds) {
    const [x, y] = cen(h.pts), who = owner[h.id];
    if (who) svg += `<text class="tag" x="${x}" y="${y - 6}" text-anchor="middle" fill="${COLOR[who[0]]}">${who.join("+")}</text>`;
    if (showIds || who) svg += `<text class="hid ptxt" x="${x}" y="${y + (who ? 12 : 4)}" text-anchor="middle">${esc(h.id)}</text>`;
  }
  for (const l of LIMBS) { const q = v.pts[p][l]; if (q) svg += `<circle class="pipe" cx="${q[0]}" cy="${q[1]}" r="13" stroke="${COLOR[l]}"/>`; }
  box.className = "frame" + (bare ? " bare" : "");
  box.innerHTML = `<img src="frames/move_${pad(m.move)}_${p}.jpg" alt="${p}"><svg viewBox="0 0 ${v.w} ${v.h}" preserveAspectRatio="none">${svg}<text class="hov" text-anchor="middle"></text></svg>`;
  const hov = box.querySelector(".hov");
  box.querySelectorAll(".hold").forEach(el => {
    el.addEventListener("click", () => { if (!dragged) assign(p, el.dataset.id); });
    el.addEventListener("mouseenter", () => {  // hold ID next to the hovered outline
      const pts = v.holds.find(h => h.id === el.dataset.id).pts, [x, y] = cen(pts);
      hov.setAttribute("x", x); hov.setAttribute("y", Math.min(...pts.map(q => q[1])) - 6); hov.textContent = el.dataset.id;
    });
    el.addEventListener("mouseleave", () => { hov.textContent = ""; });
  });
  applyZoom(p);
}
// Wheel zooms at the cursor, drag pans, double-click resets. A drag never counts as a hold click.
const zoom = {before: {s: 1, x: 0, y: 0}, after: {s: 1, x: 0, y: 0}};
let dragged = false;
function applyZoom(p) { const z = zoom[p]; $("#f_"+p).style.transform = `translate(${z.x}px,${z.y}px) scale(${z.s})`; }
PH.forEach(p => {
  const stage = $("#f_"+p).parentElement;
  stage.addEventListener("wheel", e => {
    e.preventDefault();
    const z = zoom[p], r = $("#f_"+p).getBoundingClientRect();
    const lx = (e.clientX - r.left) / z.s, ly = (e.clientY - r.top) / z.s;
    const s = Math.min(8, Math.max(1, z.s * (e.deltaY < 0 ? 1.25 : 0.8)));
    z.x += (e.clientX - lx * s) - r.left; z.y += (e.clientY - ly * s) - r.top; z.s = s;
    if (s === 1) z.x = z.y = 0;
    applyZoom(p);
  }, {passive: false});
  let start = null;
  stage.addEventListener("pointerdown", e => { start = {x: e.clientX, y: e.clientY, zx: zoom[p].x, zy: zoom[p].y}; dragged = false; });
  window.addEventListener("pointermove", e => {
    if (!start) return;
    const dx = e.clientX - start.x, dy = e.clientY - start.y;
    if (Math.abs(dx) + Math.abs(dy) > 5) dragged = true;
    if (dragged && zoom[p].s > 1) { zoom[p].x = start.zx + dx; zoom[p].y = start.zy + dy; applyZoom(p); }
  });
  window.addEventListener("pointerup", () => { start = null; });
  stage.addEventListener("dblclick", () => { zoom[p] = {s: 1, x: 0, y: 0}; applyZoom(p); });
});
function drawSide() {
  const m = MOVES[cur], r = rec(m);
  document.querySelectorAll("table tr").forEach((tr, i) => {
    if (!i) return; const p = PH[i - 1];
    tr.querySelectorAll("td").forEach((td, j) => {
      const l = LIMBS[j], v = r[p][l];
      td.innerHTML = `<button class="${act.p === p && act.l === l ? "active" : ""} ${v ? "" : "empty"}" style="color:${v ? COLOR[l] : ""}">${v ? esc(OFF[v] || v) : "?"}</button>`;
      td.firstChild.onclick = () => { act = {p, l}; drawSide(); };
    });
  });
  const d = derive(r);
  $("#derived").innerHTML = `옮긴 손발: <b>${d.limb}</b>${d.target ? ` → <b>${esc(d.target)}</b>` : ""}` +
    `<br><span style="color:var(--mute)">파이프라인: ${m.moved_limb} → ${esc(m.pipeline_target)}</span>`;
  document.querySelectorAll("[data-f]").forEach(row => {
    const f = row.dataset.f;
    row.innerHTML = CHIPS[f].map(o => `<button class="${r[f] === o ? "on" : ""}">${o}</button>`).join("");
    row.querySelectorAll("button").forEach((b, i) => b.onclick = () => { r[f] = CHIPS[f][i]; persist(); drawSide(); });
  });
  $("#notes").value = r.notes;
  const n = MOVES.filter(x => store[uid(x)]?.saved).length;
  $("#progress").textContent = `${cur + 1} / ${MOVES.length} · 완료 ${n}`;
}
function render() {
  const m = MOVES[cur], t = m.times;
  $("#info").innerHTML = `<b>#${m.move}</b> · ${esc(m.video)} · ${esc(m.time_s)}s · 판정 ${esc(m.v2_verdict)}` +
    (store[uid(m)]?.saved ? ` · <span style="color:var(--done)">저장됨</span>` : "") +
    (m.view.source === "overlay" ? ` · <span class="note">원본 영상 없음: 확인용 영상에서 뽑은 사진</span>` : "");
  $("#t0").textContent = `${t[0]}–${t[1]}s`; $("#t1").textContent = `${t[2]}–${t[3]}s`;
  $("#moving").src = `frames/move_${pad(m.move)}_moving.jpg`;
  PH.forEach(drawFrame); drawSide(); drawNav();
}
function assign(p, val) {
  const r = rec(MOVES[cur]); r[p][act.l] = val; persist();  // a click on either photo sets the selected limb in that phase
  const i = LIMBS.indexOf(act.l);  // walk LH, RH, LF, RF before, then the same after
  act = i < 3 ? {p, l: LIMBS[i + 1]} : {p: p === "before" ? "after" : "before", l: "LH"};
  PH.forEach(drawFrame); drawSide();
}
function go(i) {
  cur = Math.max(0, Math.min(MOVES.length - 1, i)); act = {p: "before", l: "LH"};
  PH.forEach(p => { zoom[p] = {s: 1, x: 0, y: 0}; }); render();
}
function save() {
  const r = rec(MOVES[cur]);
  if (!filled(r) && !confirm("비어 있는 칸(?)이 있어요. 그래도 저장할까요?")) return;
  r.saved = true; persist();
  const next = MOVES.findIndex((x, i) => i > cur && !store[uid(x)]?.saved);
  go(next < 0 ? cur + 1 : next);
}
function drawNav() {
  $("#nav").innerHTML = MOVES.map((m, i) => `<a class="${store[uid(m)]?.saved ? "done" : ""} ${i === cur ? "cur" : ""}" data-i="${i}">${m.move}</a>`).join("");
  $("#nav").querySelectorAll("a").forEach(a => a.onclick = () => { $("#nav").classList.remove("open"); go(+a.dataset.i); });
}
$("#off").innerHTML = Object.entries(OFF).map(([k, v]) => `<button data-v="${k}">${v}</button>`).join("");
$("#off").querySelectorAll("button").forEach(b => b.onclick = () => assign(act.p, b.dataset.v));
$("#notes").addEventListener("input", e => { rec(MOVES[cur]).notes = e.target.value; persist(); });
$("#prev").onclick = () => go(cur - 1); $("#next").onclick = () => go(cur + 1); $("#save").onclick = save;
$("#list").onclick = () => $("#nav").classList.toggle("open");
$("#ids").onclick = () => { showIds = !showIds; $("#ids").classList.toggle("on", showIds); PH.forEach(drawFrame); };
$("#bare").onclick = () => { bare = !bare; $("#bare").classList.toggle("on", bare); PH.forEach(drawFrame); };
const modal = $("#modal");
$("#moving").onclick = () => { modal.querySelector("img").src = $("#moving").src; modal.classList.add("open"); };
modal.onclick = () => modal.classList.remove("open");
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA" || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase(), r = rec(MOVES[cur]);
  if (k >= "1" && k <= "8") { const n = +k - 1; act = {p: PH[n >> 2], l: LIMBS[n & 3]}; drawSide(); }
  else if (k === "a") assign(act.p, "air"); else if (k === "w") assign(act.p, "wall");
  else if (k === "m") assign(act.p, "mat"); else if (k === "x") assign(act.p, "?");
  else if (k === "r") assign(act.p, pipeVal(MOVES[cur][`pipe_${act.p}_${act.l}`]));
  else if (k === "i") $("#ids").click(); else if (k === "h") $("#bare").click();
  else if (k === "v") $("#moving").click(); else if (k === "escape") modal.classList.remove("open");
  else if (k === "arrowleft") go(cur - 1); else if (k === "arrowright") go(cur + 1);
  else if (k === "enter") save(); else return;
  e.preventDefault();
});
$("#export").onclick = () => {
  const base = Object.keys(MOVES[0]).filter(c => c !== "view" && c !== "times");
  const cols = base.concat(LIMBS.map(l => "true_before_"+l), LIMBS.map(l => "true_after_"+l),
    ["true_moved_limb","true_target","body_contact","phase","pose_error","notes","reviewed"]);
  const q = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const rows = MOVES.map(m => {
    const r = store[uid(m)], d = r ? derive(r) : {limb: "", target: ""};
    const val = c => c in m && !c.startsWith("true_") ? m[c] : !r ? "" :
      c.startsWith("true_before_") ? r.before[c.slice(12)] : c.startsWith("true_after_") ? r.after[c.slice(11)] :
      c === "true_moved_limb" ? d.limb : c === "true_target" ? d.target : c === "reviewed" ? r.saved : r[c];
    return cols.map(c => q(val(c))).join(",");
  });
  const blob = new Blob(["﻿" + [cols.join(",")].concat(rows).join("\n")], {type: "text/csv"});
  const a = Object.assign(document.createElement("a"), {href: URL.createObjectURL(blob), download: "gate_labels_filled.csv"});
  a.click(); URL.revokeObjectURL(a.href);
};
go(Math.max(0, MOVES.findIndex(m => !store[uid(m)]?.saved)));
</script></body></html>"""


if __name__ == "__main__":
    main()
