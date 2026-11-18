# Waits for the ClimbInst run, then trains YOLO11x-seg on orackgarock_v2 (6 types) with the team recipe.
cd ~/dolj/climb-exp-nm/models
while pgrep -f "holdseg_train.py --root" > /dev/null; do sleep 120; done
date; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
~/climb-exp/.venv/bin/python -u ../scripts/holdseg_train.py --data ~/dolj/orackgarock/orackgarock.yaml --imgsz 1024 --batch 32 --device 3,4 --hsv-h 0 --degrees 5 --project ../runs/holdseg --name orackgarock_x1024
