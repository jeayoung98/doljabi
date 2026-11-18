#!/bin/bash
# Server bash, run from ~/dolj/climb-exp-nm with nohup.
# Waits for the teammate's doljabi extraction (~/climb-exp, 16 shards), then builds the next-move dataset from
# their bundles without writing into them: each bundle is mirrored here as symlinks, with a real
# experiments/stances/ folder for stance_corpus.py to write into.
set -u
cd ~/dolj/climb-exp-nm
PY=~/climb-exp/.venv/bin/python
TEAM=~/climb-exp/data/doljabi/processed
MINE=data/doljabi

while pgrep -f 'doljabi/shards' > /dev/null; do sleep 300; done
echo "$(date) team extraction finished: $(ls $TEAM | grep -vc '^_') bundles"

mkdir -p $MINE
for b in $TEAM/*/; do
  n=$(basename "$b")
  [[ $n == _* || $n == .* ]] && continue
  [ -f "$b/meta.json" ] || continue
  mkdir -p "$MINE/$n/experiments/stances"
  for f in "$b"*; do [ "$(basename "$f")" = experiments ] || ln -sfn "$f" "$MINE/$n/"; done
  for e in "$b"experiments/*; do [ "$(basename "$e")" = stances ] || ln -sfn "$e" "$MINE/$n/experiments/"; done
done
sed "s#^\(\s*output_dir:\).*#\1 $MINE#" configs/default.yaml > configs/doljabi_nm.yaml

LABELS=~/climb-exp/data/doljabi/labels_all.csv
head -1 "$LABELS" | grep -q 'file_name.*seg_type.*start_frame.*end_frame' || LABELS=data/labels/dolj_labels.csv
echo "labels: $LABELS"

GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
set -e
$PY scripts/stance_corpus.py --config configs/doljabi_nm.yaml
$PY scripts/nextmove_dataset.py --config configs/doljabi_nm.yaml --labels "$LABELS"
$PY scripts/nextmove_baselines.py --config configs/doljabi_nm.yaml
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/nextmove_holdmodel.py --config configs/doljabi_nm.yaml --seeds 3
echo "$(date) done"
