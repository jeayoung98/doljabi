# Waits for the ClimbInst run, then trains the yolo11x-cls hold type classifier on orackgarock crops (GPU 3).
cd ~/dolj/climb-exp-nm/models
while pgrep -f "holdseg_train.py --root" > /dev/null; do sleep 120; done
date; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
~/climb-exp/.venv/bin/python -u ../scripts/holdtype_train.py --src ~/dolj/orackgarock --out ~/dolj/orackgarock_crops --device 3 --project ../runs/holdtype --name orackgarock_x_cls
