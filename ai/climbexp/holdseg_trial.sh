cd ~/dolj/climb-exp-nm
mkdir -p logs models
cd models
~/climb-exp/.venv/bin/python -u ../scripts/holdseg_train.py --root ~/dolj/climbinst --epochs 1 --fraction 0.1 --batch 8 --imgsz 2048 --device 3 --project ../runs/holdseg --name trial
