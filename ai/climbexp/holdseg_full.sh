cd ~/dolj/climb-exp-nm/models
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
~/climb-exp/.venv/bin/python -u ../scripts/holdseg_train.py --root ~/dolj/climbinst --epochs 150 --batch 12 --imgsz 2048 --device 3,4 --project ../runs/holdseg --name climbinst_x2048
