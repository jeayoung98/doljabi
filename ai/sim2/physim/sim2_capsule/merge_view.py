"""Merge a run_view result (e.g. downloaded from the server) into the viewer folder:
python merge_view.py <run_view output dir> <viewer dir, e.g. C:/Users/SSAFY/Downloads/physim_view_1113>
Items of the run replace the same ids in the viewer (status, verdict, data/<id>.js); ids the viewer does not have are added.
The old manifest.js and data/ of the viewer are kept as manifest_before_merge.js and data_before_merge/ (once)."""
import json
import shutil
import sys
import time
from pathlib import Path


def read_manifest(p):
    t = Path(p).read_text(encoding="utf-8")
    return json.loads(t[t.index("=") + 1:].rstrip().rstrip(";"))


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    new, old = read_manifest(src / "manifest.js"), read_manifest(dst / "manifest.js")
    if not (dst / "manifest_before_merge.js").exists():
        shutil.copy(dst / "manifest.js", dst / "manifest_before_merge.js")
        if (dst / "data").exists():
            shutil.copytree(dst / "data", dst / "data_before_merge")
    (dst / "data").mkdir(exist_ok=True)
    by_id = {x["id"]: x for x in old["items"]}
    n_upd = n_add = n_data = 0
    for it in new["items"]:
        if it.get("status") == "pending":
            continue                                    # the run did not get to it: keep what the viewer has
        d = src / "data" / f"{it['id']}.js"
        if d.exists():
            shutil.copy(d, dst / "data" / d.name)
            n_data += 1
        it["ts"] = it.get("ts") or int(time.time())
        if it["id"] in by_id:
            by_id[it["id"]].update(it)
            n_upd += 1
        else:
            old["items"].append(it)
            by_id[it["id"]] = it
            n_add += 1
    old["updated"] = time.time()
    # keep the list in the order: real, cand, check, synth (ids with the same group stay together)
    order = {"real": 0, "cand": 1, "sure": 2, "check": 3, "synth": 4}
    pos = {x["id"]: i for i, x in enumerate(old["items"])}
    old["items"].sort(key=lambda x: (order.get(x["group"], 9), pos[x["id"]]))
    body = json.dumps(old, ensure_ascii=False, separators=(",", ":"))
    (dst / "manifest.js").write_text(f"window.PV_MANIFEST={body};", encoding="utf-8")
    print(f"updated {n_upd}, added {n_add}, data files {n_data}")


if __name__ == "__main__":
    main()
