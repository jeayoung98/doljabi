"""Handover zip: code + docs + coefficient files + result tables + result pictures. No videos, no climbers.csv, no review images (faces).
usage: make_handover_zip.py <analysis_dir> <out.zip>"""
import sys, os, glob, zipfile
A, out = sys.argv[1:3]
pat = ["tools/eval/*.py", "tools/eval/*.md", "review.bat", "holds/*_coeffs.json", "holdmaps/G16.json", "stance/*.csv", "stance/*.txt",
       "stance/show/*.jpg", "stance/show/index.html", "stance/photo/*", "stance/G16/*", "stance/G16/plan/*", "stance/G16/plan_v1/*", "contacts/20261026_*_align.jpg", "inventory/groups/G16_wall.jpg"]
files = sorted({p for g in pat for p in glob.glob(os.path.join(A, g)) if os.path.isfile(p)})
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files: z.write(p, os.path.relpath(p, A))
print(f"{len(files)} files, {os.path.getsize(out) / 1e6:.1f} MB → {out}")
