"""새 규칙 단계별 검증(3~6단계) 요청 세트를 결과 보기 전에 고정한다. 시드 1117, 같은 입력이면 같은 목록.

  python -X utf8 verify_sets_1117.py <옛 1117 결과 폴더(P2/ P4/ manifest.js 가 있는 곳)>

입력: physim/shared/inputs/sim_send_1117/{all_real,last_real,cut}. 출력: 같은 폴더의 검증_3단계 ~ 검증_6단계/*.json 과 검증_목록.md.
- 3·4단계: all_real 에서 정합 실패(unreliable, v1bca68c2be5 전체)를 뺀 실제 동작 중 파랑 18 / 빨강 12. 벽마다 영상에 고르게 나누고,
  영상 안에서는 지금까지 덜 뽑힌 손발(lh rh lf rf)을 먼저, 같으면 시드 무작위. 30개를 시드로 섞어 앞 10개 3단계, 뒤 20개 4단계.
  후보는 실제 동작('real') 하나만 남긴다.
- 5단계: last_real 10개(실제 동작 하나만, unreliable 도 표에 표시하고 넣음) + cut 2개(실제 동작이 없어 후보 10개 그대로).
- 6단계: 3·4단계 30개 동작의 후보 상위 3개(id 0~2) + 실제 동작.
옛 판정은 1117 결과(manifest.js)의 그 후보 판정이다. cut 은 옛 결과 id 가 같은 번호의 all 동작과 겹쳐 적지 않는다. 판정 없음(null)은 대부분 '현재 자세를 풀지 못해 채점하지 않음'."""
import json
import random
import sys
from collections import Counter
from pathlib import Path

SEED = 1117
IN = Path(__file__).resolve().parent.parent / "physim" / "shared" / "inputs" / "sim_send_1117"
COLOR = {"1102-01-P4": "파랑", "1102-01-P2": "빨강"}
KO_LIMB = {"lh": "왼손", "rh": "오른손", "lf": "왼발", "rf": "오른발"}
KO_V = {"pass": "통과", "borderline": "경계", "dynamic": "동적", "fail": "실패", None: "채점 안 함"}


def load(d):
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((IN / d).glob("*.json"))}


def old_verdicts(res):
    out = {}
    for w in ("P2", "P4"):
        t = (res / w / "manifest.js").read_text(encoding="utf-8")
        for it in json.loads(t[t.index("=") + 1:].rstrip().rstrip(";"))["items"]:
            out[it["id"]] = it
    return out


def pick(rows, n_by_wall, rng):
    chosen = []
    for wall, n in n_by_wall.items():
        vids = {}
        for k, r in rows.items():
            if r["wall"] == wall:
                vids.setdefault(r["meta"]["video_id"], []).append(k)
        order = sorted(vids)
        rng.shuffle(order)
        quota = {v: 0 for v in order}
        for i in range(n):                                 # round robin, skipping videos that ran out
            for v in sorted(order, key=lambda v: (quota[v], order.index(v))):
                if quota[v] < len(vids[v]):
                    quota[v] += 1
                    break
        limbs = Counter()
        for v in order:
            pool = vids[v][:]
            rng.shuffle(pool)
            for _ in range(quota[v]):
                k = min(pool, key=lambda k: sum(limbs[l] for l in rows[k]["meta"]["real"]["moved"]))
                pool.remove(k)
                limbs.update(rows[k]["meta"]["real"]["moved"])
                chosen.append(k)
    rng.shuffle(chosen)
    return chosen


def keep(req, ids):
    r = json.loads(json.dumps(req))
    r["candidates"] = [c for c in r["candidates"] if c["id"] in ids]
    return r


def main():
    old = old_verdicts(Path(sys.argv[1]))
    rng = random.Random(SEED)
    allr = {k: r for k, r in load("all_real").items() if not r["meta"]["unreliable"]}
    chosen = pick(allr, {"1102-01-P4": 18, "1102-01-P2": 12}, rng)
    last, cut = load("last_real"), load("cut")
    sets = {
        "검증_3단계": [(k, keep(allr[k], {"real"})) for k in chosen[:10]],
        "검증_4단계": [(k, keep(allr[k], {"real"})) for k in chosen[10:]],
        "검증_5단계": [(k, keep(r, {"real"})) for k, r in last.items()] + [(f"{k}_cut", r) for k, r in cut.items()],
        "검증_6단계": [(k, keep(allr[k], {0, 1, 2, "real"})) for k in chosen],
    }
    md = ["# 새 규칙 단계별 검증 세트 (1117, 결과 보기 전에 고정)", "",
          f"`tools/verify_sets_1117.py` 로 만듦 (시드 {SEED}). 요청 형식은 `all_real` 과 같고 후보만 줄였다. 옛 판정 = 1117 첫 실행(3번 방식) 결과.", "",
          "- 3·4단계 풀: `all_real` 87개 중 unreliable(v1bca68c2be5 15개) 제외 72개. vbbcad00e64c·v689c5fe030d 는 `all` 에 없음(카메라가 움직이는 영상), cut 은 `all` 에 없음.",
          "- 3·4단계 30개는 5단계 last 와 겹칠 수 있다(영상의 마지막 동작이 뽑힌 경우). 표의 '마지막' 칸에 표시.",
          "- 6단계 30개 = 3·4단계 30개 동작 그대로, 후보 0·1·2 + 실제.", ""]
    for name, rows in sets.items():
        (IN / name).mkdir(exist_ok=True)
        md += [f"## {name} ({len(rows)}개) — `physim/shared/inputs/sim_send_1117/{name}/`", "",
               "| # | 파일 | 영상 | 동작 | 문제 | 움직인 손발 | 후보 | 옛 판정 | 마지막 |", "|---|---|---|---|---|---|---|---|---|"]
        lims = Counter()
        for i, (k, r) in enumerate(rows, 1):
            (IN / name / f"{k}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
            m, row = r["meta"], k.removesuffix("_cut")
            real = m.get("real")
            moved = real["moved"] if real else []
            lims.update(moved)
            ids = [c["id"] for c in r["candidates"]]
            ov = [f"{c}:{KO_V.get((old.get(f'{row}__{c}') or {}).get('verdict'), '?')}" if f"{row}__{c}" in old else f"{c}:없음"
                  for c in ids] if not k.endswith("_cut") else ["확인 못 함 (옛 결과 이름이 같은 영상·번호의 all 동작과 겹침)"]
            md.append(f"| {i} | {k}.json | {m['file_name']} | #{m['move_no']}{' (끊긴 뒤)' if k.endswith('_cut') else ''} | {COLOR[r['wall']]} | "
                      f"{'+'.join(KO_LIMB[l] for l in moved) or '— (실제 동작 없음)'} | {len(ids)} | {', '.join(ov)}"
                      f"{' · 정합 실패' if m['unreliable'] else ''} | {'✓' if row in last else ''} |")
        walls = Counter(COLOR[r["wall"]] for _, r in rows)
        md += ["", f"문제: {dict(walls)} · 영상: {dict(Counter(r['meta']['video_id'] for _, r in rows))} · "
                   f"손발: {', '.join(f'{KO_LIMB[l]} {lims[l]}' for l in KO_LIMB)}", ""]
    (IN / "검증_목록.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
