"""벽(문제 G번호) 단위 학습/평가 분할. 파일명에 G01~G15 가 들어 있다고 가정.
  python scripts/split_eval.py --coco data/prelabel/all.json --eval G03 G08 G12 --out data/eval/split.json
같은 벽의 등반 프레임도 같은 쪽으로 간다. 평가 벽은 학습에 절대 넣지 않는다.
"""
import argparse, json, re
def wall(name):
    m = re.search(r"G(\d{2})", name); return f"G{m.group(1)}" if m else None
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--coco", required=True); ap.add_argument("--eval", nargs="+", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    c = json.load(open(a.coco)); ev = set(a.eval); tr, te, unk = [], [], []
    for im in c["images"]:
        w = wall(im["file_name"]); (unk if w is None else te if w in ev else tr).append(im["file_name"])
    json.dump({"eval_walls": sorted(ev), "train": tr, "eval": te, "unassigned": unk}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"train {len(tr)}  eval {len(te)}  unassigned(no G id) {len(unk)}"); [print("  ?", u) for u in unk[:10]]
if __name__ == "__main__": main()
