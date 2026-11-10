"""VLM comparison, stages 0 and 1 (no VLM is called here).

Stage 0:
  type-value    judge_v2 on every real single-limb gate move, once with all holds as jugs (as the gate)
                and --reps times with each used hold given a random type from synth.WALL_KINDS.
                If typing the holds rarely flips PASS / not PASS, a hold-type classifier buys the judge little.
  unknown-runs  every run of "unknown" hand contact in the usable corpus bundles, with what surrounds it
                (same hold / different holds / a hold and none / none both sides / video edge), so the
                unknown-hand labelling set can be sampled per category.
Stage 1:
  kit           blind labelling kit: hold crops (type, pull direction) and unknown-hand items (all hold_none
                runs, a sample of none_both and edge runs, plus visible-hand controls mixed in unmarked).
                Writes <out>/kit/{img/, label.html} for the labeller and <out>/kit_key.csv (pipeline side,
                kept out of the kit folder). A random subset is flagged for a second labeller (label.html#double).

Writes to --out (default data/synth/vlm_probe).
Example: python scripts/vlm_probe.py type-value --reps 20
         python scripts/vlm_probe.py unknown-runs
         python scripts/vlm_probe.py kit
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from climbexp.contacts import NONE, UNKNOWN, _runs  # noqa: E402

FLIP_STOP = 0.10  # plan: below this mean flip rate, park the hold-type experiment
HANDS = ["LH", "RH"]


def type_value(a) -> None:
    # Heavy imports (judge, torch via eval_real) only for this command.
    from eval_real import UNSET, real_rows
    from gate_label_kit import verdict
    from climbexp.synth import LIMBS, WALL_KINDS

    processed = a.corpus.parent
    single = pd.read_csv(a.corpus / "moves.csv").query("n_changed == 1").reset_index(drop=True)
    stature = pd.read_csv(a.corpus / "corpus_summary.csv").set_index("video_id").stature_px
    targets = real_rows(a.corpus, processed, a.height).query("is_target")
    rng = np.random.default_rng(a.seed)
    kinds, p = list(WALL_KINDS), np.array(list(WALL_KINDS.values()))
    rows = []
    for row in targets.itertuples():
        mv = single.iloc[row.move]
        holds = json.loads((processed / mv.video_id / "holds.json").read_text(encoding="utf-8"))
        floor_v = min(-h["center_px"][1] * a.height / stature[mv.video_id] for h in holds)
        base = verdict(row, mv, floor_v)
        # sorted: set order of strings changes between runs, and the rng draws follow it
        ids = sorted(({mv[f"{l}_from"] for l in LIMBS} | {mv[f"{row.limb}_to"]}) - set(UNSET))
        out = [verdict(row, mv, floor_v, dict(zip(ids, rng.choice(kinds, len(ids), p=p)))) for _ in range(a.reps)]
        flips = [o for o in out if (o == "PASS") != (base == "PASS")]
        rows.append({"move": int(row.move), "video": mv.video_id, "limb": row.limb, "target": mv[f"{row.limb}_to"],
                     "n_typed_holds": len(ids), "base": base, "random_pass_rate": np.mean([o == "PASS" for o in out]),
                     "flip_rate": len(flips) / a.reps, "flip_examples": " | ".join(sorted(set(flips))[:3])})
        print(f"move {row.move} {mv.video_id} {row.limb}: base {base}, flip {rows[-1]['flip_rate']:.2f}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(a.out / "type_value.csv", index=False, encoding="utf-8-sig")
    mean = t.flip_rate.mean()
    print(f"{len(t)} moves, base PASS {(t.base == 'PASS').mean():.2f}, moves with any flip {(t.flip_rate > 0).mean():.2f}, "
          f"mean flip rate {mean:.3f} -> {'continue' if mean >= FLIP_STOP else 'park'} hold-type experiment (cut {FLIP_STOP})")


def category(prev, nxt) -> str:
    """Context of an unknown run from its neighbours (never unknown themselves: runs are maximal)."""
    if prev is None or nxt is None:
        return "edge"
    held = [x != NONE for x in (prev, nxt)]
    if all(held):
        return "same_hold" if prev == nxt else "diff_hold"
    return "hold_none" if any(held) else "none_both"


def panel_frames(frames: np.ndarray, s: int, e: int) -> dict:
    """Frames shown for a run s..e: the last frame before it, its middle (the one labelled), the first after it."""
    return {"before_frame": int(frames[max(s - 1, 0)]), "mid_frame": int(frames[(s + e) // 2]),
            "after_frame": int(frames[min(e + 1, len(frames) - 1)])}


def unknown_rows(g: pd.DataFrame, video_id: str, limb: str) -> list[dict]:
    """One row per unknown run of one limb; g is that limb's contacts.parquet rows."""
    g = g.sort_values("frame_idx").reset_index(drop=True)
    lab, t, fr = g.hold_id.tolist(), g.timestamp_ms.to_numpy(), g.frame_idx.to_numpy()
    rows = []
    for s, e, v in _runs(lab):
        if v != UNKNOWN:
            continue
        prev, nxt = (lab[s - 1] if s > 0 else None), (lab[e + 1] if e + 1 < len(lab) else None)
        before = g.iloc[s - 1] if s > 0 else None  # last visible frame: candidate hold and how fast it was moving
        rows.append({"video_id": video_id, "limb": limb, "start_frame": int(fr[s]), "end_frame": int(fr[e]),
                     "start_ms": float(t[s]), "dur_ms": float(t[e] - t[s]), "n_frames": e - s + 1,
                     "prev": prev, "next": nxt, "category": category(prev, nxt),
                     "prev_nearest": None if before is None else before.nearest_hold,
                     "prev_gap_stature": np.nan if before is None else before.gap_stature,
                     "prev_speed_stature_s": np.nan if before is None else before.speed_stature_s, **panel_frames(fr, s, e)})
    return rows


def held_rows(g: pd.DataFrame, video_id: str, limb: str, min_ms: float = 300) -> list[dict]:
    """Visible on-hold runs of at least min_ms: controls, framed exactly like the unknown items."""
    g = g.sort_values("frame_idx").reset_index(drop=True)
    lab, t, fr = g.hold_id.tolist(), g.timestamp_ms.to_numpy(), g.frame_idx.to_numpy()
    return [{"video_id": video_id, "limb": limb, "start_frame": int(fr[s]), "end_frame": int(fr[e]), "start_ms": float(t[s]),
             "dur_ms": float(t[e] - t[s]), "n_frames": e - s + 1, "prev": v, "next": v, "category": "control", **panel_frames(fr, s, e)}
            for s, e, v in _runs(lab) if v not in (NONE, UNKNOWN) and t[e] - t[s] >= min_ms]


def usable(corpus: Path) -> list[str]:
    s = pd.read_csv(corpus / "corpus_summary.csv")
    return s.loc[s.status.eq("ok"), "video_id"].tolist()


def corpus_contacts(corpus: Path, limbs: list[str]):
    """(video_id, limb, contacts rows) for every usable bundle that has a contact table."""
    for vid in usable(corpus):
        path = corpus.parent / vid / "experiments/contacts/contacts.parquet"
        if not path.exists():
            print(f"skip {vid}: no contacts.parquet (run the batch with --contacts)")
            continue
        c = pd.read_parquet(path)
        for limb, g in c[c.limb.isin(limbs)].groupby("limb"):
            yield vid, limb, g


def unknown_runs(a) -> None:
    rows, frames = [], []
    for vid, limb, g in corpus_contacts(a.corpus, a.limbs):
        rows += unknown_rows(g, vid, limb)
        frames.append({"limb": limb, "frames": len(g), "unknown": int((g.hold_id == UNKNOWN).sum())})
    runs = pd.DataFrame(rows)
    runs.to_csv(a.out / "unknown_runs.csv", index=False, encoding="utf-8-sig")
    f = pd.DataFrame(frames).groupby("limb").sum()
    print("unknown frame share:", (f.unknown / f.frames).round(3).to_dict())
    table = runs.groupby(["limb", "category"]).agg(runs=("dur_ms", "size"), total_s=("dur_ms", lambda d: d.sum() / 1000),
                                                    median_ms=("dur_ms", "median"), share_300ms=("dur_ms", lambda d: (d >= 300).mean()),
                                                    with_prev_nearest=("prev_nearest", lambda s: s.notna().mean())).round(3)
    table.to_csv(a.out / "unknown_summary.csv", encoding="utf-8-sig")
    print(table.to_string())


def sample_contacts(runs: pd.DataFrame, controls: pd.DataFrame, n_none_both: int, n_edge: int, n_controls: int, seed: int) -> pd.DataFrame:
    """All hold_none runs, a sample of none_both / edge runs and of controls (same_hold is already inferred)."""
    take = lambda d, n: d.sample(min(n, len(d)), random_state=seed)
    return pd.concat([runs[runs.category.eq("hold_none")], take(runs[runs.category.eq("none_both")], n_none_both),
                      take(runs[runs.category.eq("edge")], n_edge), take(controls, n_controls)], ignore_index=True)


def kit(a) -> None:
    import cv2
    from climbexp.camera import homography_lookup, into_reference
    from climbexp.io_video import iter_frames
    from gate_label_kit import COL, draw, source_video

    processed, rng = a.corpus.parent, np.random.default_rng(a.seed)
    kit_dir = a.out / "kit"
    (kit_dir / "img").mkdir(parents=True, exist_ok=True)

    # Contact items: unknown runs per plan plus controls, shuffled so controls are not recognisable by id.
    runs, ctrl = [], []
    for vid, limb, g in corpus_contacts(a.corpus, HANDS):
        runs += unknown_rows(g, vid, limb)
        ctrl += held_rows(g, vid, limb)
    contact = sample_contacts(pd.DataFrame(runs), pd.DataFrame(ctrl), a.none_both, a.edge, a.controls, a.seed)
    contact = contact.sample(frac=1, random_state=a.seed).reset_index(drop=True)
    contact["item_id"] = [f"c{i + 1:03d}" for i in range(len(contact))]
    contact["kind"] = "contact"

    # Hold items: SAM-outlined holds, an even share per usable bundle, cut from the frame the mask came from.
    holds, typed = {}, []
    vids = usable(a.corpus)
    per = -(-a.holds // len(vids))
    for vid in vids:
        holds[vid] = json.loads((processed / vid / "holds.json").read_text(encoding="utf-8"))
        cand = [h for h in holds[vid] if h.get("polygon_px")]
        for k in rng.choice(len(cand), min(per, len(cand)), replace=False):
            h = cand[k]
            typed.append({"video_id": vid, "hold_id": h["hold_id"], "mask_frame": int(h.get("mask_frame_idx") or 0)})
    typed = pd.DataFrame(typed).sample(frac=1, random_state=a.seed).head(a.holds).reset_index(drop=True)
    typed["item_id"] = [f"t{i + 1:03d}" for i in range(len(typed))]
    typed["kind"] = "type"
    for d, n in ((typed, a.double_holds), (contact, a.double_contacts)):
        d["double"] = d.index.isin(rng.choice(len(d), min(n, len(d)), replace=False))

    # Jobs per decoded frame, so each frame is cropped on arrival and never kept whole.
    jobs: dict[str, dict[int, list]] = {}
    for it in typed.itertuples():
        jobs.setdefault(it.video_id, {}).setdefault(it.mask_frame, []).append(("type", it))
    for it in contact.itertuples():
        for slot in ("before_frame", "mid_frame", "after_frame"):
            jobs.setdefault(it.video_id, {}).setdefault(getattr(it, slot), []).append((slot, it))

    panels, done = {}, set()
    for vid in sorted(jobs):
        meta = json.loads((processed / vid / "meta.json").read_text(encoding="utf-8"))
        w, h = meta["width"], meta["height"]
        byid = {x["hold_id"]: x for x in holds[vid]}
        limbs = pd.read_parquet(processed / vid / "limbs.parquet").set_index(["frame_idx", "limb"])
        to_reference = homography_lookup(pd.read_parquet(processed / vid / "camera.parquet"))
        want = jobs[vid]
        print(f"{vid}: {sum(map(len, want.values()))} crops from {len(want)} frames", flush=True)
        for fr in iter_frames(source_video(meta)):
            if fr.frame_idx not in want:
                continue
            img = into_reference(fr.image, to_reference(fr.frame_idx))
            for slot, it in want.pop(fr.frame_idx):
                if slot == "type":
                    cv2.imwrite(str(kit_dir / "img" / f"{it.item_id}.jpg"), hold_panel(img, byid[it.hold_id], w, h),
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                    done.add(it.item_id)
                    continue
                frames = (it.before_frame, it.mid_frame, it.after_frame)
                pts = limbs.reindex([(f, l) for f in frames for l in ("LH", "RH", "LF", "RF")])[["x_px", "y_px"]].dropna().to_numpy()
                m = 260
                focus = (((int(max(pts[:, 0].min() - m, 0)), int(max(pts[:, 1].min() - m, 0))),
                          (int(min(pts[:, 0].max() + m, w)), int(min(pts[:, 1].max() + m, h)))) if len(pts) else ((0, 0), (w, h)))
                canvas = img.copy()
                if slot != "mid_frame":  # the labelled limb where it was last / next seen; never on the labelled frame
                    x, y = limbs.loc[(fr.frame_idx, it.limb), ["x_px", "y_px"]]
                    if np.isfinite(x) and np.isfinite(y):
                        cv2.circle(canvas, (int(x), int(y)), 14, COL[it.limb], 3)
                title = {"before_frame": "BEFORE", "mid_frame": f"LABEL THIS FRAME: {it.limb}", "after_frame": "AFTER"}[slot]
                got = panels.setdefault(it.item_id, {})
                got[slot] = draw(canvas, holds[vid], None, None, focus, title)
                if len(got) == 3:  # write as soon as complete: panels are ~3 MB each
                    p = [panels.pop(it.item_id)[s] for s in ("before_frame", "mid_frame", "after_frame")]
                    gap = np.full((p[0].shape[0], 8, 3), 255, np.uint8)
                    cv2.imwrite(str(kit_dir / "img" / f"{it.item_id}.jpg"), np.hstack([p[0], gap, p[1], gap, p[2]]),
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
                    done.add(it.item_id)
        if want:
            print(f"  missing frames {sorted(want)[:5]}... in {vid}")

    key = pd.concat([typed, contact], ignore_index=True)
    key = key[key.item_id.isin(done)]
    key.to_csv(a.out / "kit_key.csv", index=False, encoding="utf-8-sig")
    items = [{"id": r.item_id, "kind": r.kind, "limb": r.limb if r.kind == "contact" else "", "double": bool(r.double)}
             for r in key.itertuples()]
    (kit_dir / "label.html").write_text(HTML.replace("__ITEMS__", json.dumps(items)), encoding="utf-8")
    print(f"kit: {(key.kind == 'type').sum()} hold items, {(key.kind == 'contact').sum()} contact items "
          f"({key.category.value_counts().to_dict()}), double {int(key.double.sum())} -> {kit_dir}; key {a.out / 'kit_key.csv'}")


def hold_panel(img: np.ndarray, hold: dict, w: int, h: int, height: int = 360) -> np.ndarray:
    """Tight crop (texture, no overlay) beside a wider crop with the outline (where it sits on the wall)."""
    import cv2

    (cx, cy), (x0, y0, x1, y1) = hold["center_px"], hold["bbox_px"]
    size = max(x1 - x0, y1 - y0)

    def crop(im, half):
        a, b, c, d = int(max(cx - half, 0)), int(max(cy - half, 0)), int(min(cx + half, w)), int(min(cy + half, h))
        return cv2.resize(im[b:d, a:c], (max(1, int((c - a) * height / (d - b))), height))

    ctx = img.copy()
    cv2.polylines(ctx, [np.array(hold["polygon_px"], np.int32)], True, (0, 255, 255), 2)
    return np.hstack([crop(img, 0.65 * size + 10), np.full((height, 8, 3), 255, np.uint8), crop(ctx, 2 * size + 40)])


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>홀드·접촉 판독</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#dcdcd8;--acc:#2d6cdf;--done:#2e8b57}
@media (prefers-color-scheme: dark){:root{--bg:#161618;--card:#202024;--ink:#ececee;--mute:#a0a0a8;--line:#36363c;--acc:#6f9cff;--done:#5cc28a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,"Malgun Gothic",sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header h1{font-size:16px;margin:0}#progress{color:var(--mute)}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink);cursor:pointer}
button.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
input,select,textarea{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px}
main{max-width:1680px;margin:0 auto;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;margin-bottom:16px;padding:14px}
.card.done{border-color:var(--done)}.card h2{font-size:15px;margin:0 0 8px}
.card img{max-width:100%;height:auto;border-radius:6px;display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin-top:10px}
label{display:flex;flex-direction:column;gap:3px;font-size:13px;color:var(--mute)}
details{margin-bottom:12px}summary{cursor:pointer;font-weight:600}
</style></head><body>
<header><h1>홀드·접촉 판독</h1>
<label style="flex-direction:row;align-items:center;gap:6px">판독자 <input id="who" size="8" placeholder="이름"></label>
<span id="progress"></span><button class="primary" id="export">CSV로 내보내기</button></header>
<main>
<details open><summary>판독 방법</summary>
<ul>
<li><b>홀드 (t로 시작)</b>: 왼쪽은 홀드만 확대한 사진, 오른쪽은 노란 윤곽으로 표시한 주변 모습입니다. <b>타입</b>과 <b>방향</b>을 고릅니다. 애매하면 <code>unknown</code>을 고르세요.</li>
<li><b>방향</b>은 홀드가 손을 받쳐 주는 쪽, 즉 잡는 면이 향하는 쪽입니다. 위를 향한 보통 홀드는 N, 언더클링은 S, 잡는 면이 오른쪽을 향한 사이드풀은 E, 어느 쪽이든 되면 any입니다.</li>
<li><b>접촉 (c로 시작)</b>: 가운데 그림 <b>LABEL THIS FRAME</b> 시점에 제목에 적힌 손(LH 왼손, RH 오른손, <b>등반자 본인 기준</b>)이 잡고 있는 홀드 ID를 적습니다. 홀드가 아니면 <code>air</code>, 가려져서 알 수 없으면 <code>?</code>를 적습니다. 앞뒤 그림의 동그라미는 그 손이 직전과 직후에 보였던 위치입니다.</li>
<li>필요하면 원본 영상을 앞뒤로 돌려 봐도 됩니다. 다만 다른 사람의 답이나 파이프라인 결과는 보지 마세요.</li>
<li>입력은 이 브라우저에 판독자 이름별로 저장됩니다. 끝나면 <b>CSV로 내보내기</b>를 눌러 <code>labels_이름.csv</code>를 kit 폴더에 두세요. 두 번째 판독자는 주소 끝에 <code>#double</code>을 붙여 일부만 판독합니다.</li>
</ul></details>
<div id="cards"></div></main>
<script>
const ALL = __ITEMS__;
const ITEMS = location.hash === "#double" ? ALL.filter(x => x.double) : ALL;
const TYPES = ["", "jug", "crimp", "sloper", "pinch", "pocket", "volume", "foot_chip", "unknown"];
const DIRS = ["", "N", "NE", "E", "SE", "S", "SW", "W", "NW", "any", "unknown"];
const who = document.getElementById("who");
try { who.value = localStorage.getItem("vlm_kit_who") || ""; } catch (e) {}
let store = {};
const key = () => "vlm_kit_" + (who.value.trim() || "anon");
function load() { try { store = JSON.parse(localStorage.getItem(key()) || "{}"); } catch (e) { store = {}; } }
const save = () => { try { localStorage.setItem(key(), JSON.stringify(store)); localStorage.setItem("vlm_kit_who", who.value.trim()); } catch (e) {} };
const val = (it, k) => (store[it.id] || {})[k] || "";
const done = it => it.kind === "type" ? val(it, "true_type") && val(it, "true_pull_dir") : val(it, "true_contact");
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const sel = (it, k, opts) => `<select data-k="${k}">${opts.map(o => `<option ${val(it,k)===o?"selected":""}>${o}</option>`).join("")}</select>`;
function card(it) {
  const fields = it.kind === "type"
    ? `<label>타입${sel(it, "true_type", TYPES)}</label><label>방향${sel(it, "true_pull_dir", DIRS)}</label>`
    : `<label>${it.limb} 가 잡은 홀드 ID (air, ?)<input data-k="true_contact" value="${esc(val(it, "true_contact"))}"></label>`;
  return `<section class="card" id="${it.id}"><h2>${it.id}</h2><img loading="lazy" src="img/${it.id}.jpg" alt="${it.id}">
  <div class="grid">${fields}<label>메모<input data-k="notes" value="${esc(val(it, "notes"))}"></label></div></section>`;
}
function render() {
  load();
  document.getElementById("cards").innerHTML = ITEMS.map(card).join("");
  document.querySelectorAll(".card").forEach((el, i) => el.querySelectorAll("[data-k]").forEach(inp =>
    inp.addEventListener("change", () => { (store[ITEMS[i].id] = store[ITEMS[i].id] || {})[inp.dataset.k] = inp.value.trim(); save(); refresh(); })));
  refresh();
}
function refresh() {
  document.getElementById("progress").textContent = `완료 ${ITEMS.filter(done).length} / ${ITEMS.length}`;
  document.querySelectorAll(".card").forEach((el, i) => el.classList.toggle("done", !!done(ITEMS[i])));
}
who.addEventListener("change", render);
render();
document.getElementById("export").addEventListener("click", () => {
  const cols = ["item_id", "kind", "annotator", "true_type", "true_pull_dir", "true_contact", "notes"];
  const q = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const rows = ITEMS.map(it => [it.id, it.kind, who.value.trim(), val(it, "true_type"), val(it, "true_pull_dir"), val(it, "true_contact"), val(it, "notes")].map(q).join(","));
  const blob = new Blob(["﻿" + [cols.join(",")].concat(rows).join("\n")], {type: "text/csv"});
  const link = Object.assign(document.createElement("a"), {href: URL.createObjectURL(blob), download: `labels_${who.value.trim() || "anon"}.csv`});
  link.click(); URL.revokeObjectURL(link.href);
});
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=ROOT / "data/processed/_corpus")
    ap.add_argument("--out", type=Path, default=ROOT / "data/synth/vlm_probe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tv = sub.add_parser("type-value", help="does hold type change judge_v2 verdicts on the gate moves")
    tv.add_argument("--reps", type=int, default=20, help="random typings per move")
    tv.add_argument("--seed", type=int, default=0)
    tv.add_argument("--height", type=float, default=1.72, help="assumed climber height (m) for px -> m, as the gate")
    ur = sub.add_parser("unknown-runs", help="context and length of unknown hand-contact runs")
    ur.add_argument("--limbs", nargs="+", default=HANDS)
    kt = sub.add_parser("kit", help="blind labelling kit for stage 1")
    kt.add_argument("--holds", type=int, default=300)
    kt.add_argument("--none-both", type=int, default=25)
    kt.add_argument("--edge", type=int, default=10)
    kt.add_argument("--controls", type=int, default=40, help="visible on-hold runs mixed in unmarked")
    kt.add_argument("--double-holds", type=int, default=100, help="hold items flagged for a second labeller")
    kt.add_argument("--double-contacts", type=int, default=40)
    kt.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"type-value": type_value, "unknown-runs": unknown_runs, "kit": kit}[a.cmd](a)


if __name__ == "__main__":
    main()
