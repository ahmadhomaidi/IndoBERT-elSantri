#!/usr/bin/env bash
# Full pipeline. Run from the repository root:  bash scripts/run_all.sh
set -e
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} TORCH_THREADS=${TORCH_THREADS:-2}
mkdir -p results/logs
python src/exp_cls.py classic 0,1,2,3,4                                           > results/logs/log_classic.txt 2>&1
python src/exp_cls.py bert IndoBERT-FT      0,1,2,3,4 0,1,2,3,4 ckpt=indobert-base-p1 > results/logs/log_base.txt 2>&1
python src/exp_cls.py bert IndoBERT-SmSA-FT 0,1,2,3,4 0,1,2,3,4 ckpt=indobert-smsa    > results/logs/log_smsa.txt 2>&1
python src/exp_cls.py bert lr2e-5 0 0,1,2,3,4 lr=2e-5     > results/logs/log_lr2.txt 2>&1
python src/exp_cls.py bert lr5e-5 0 0,1,2,3,4 lr=5e-5     > results/logs/log_lr5.txt 2>&1
python src/exp_cls.py bert ep5    0 0,1,2,3,4 epochs=5    > results/logs/log_ep5.txt 2>&1
python src/exp_cls.py bert frac25 0 0,1,2,3,4 frac=0.25   > results/logs/log_f25.txt 2>&1
python src/exp_cls.py bert frac50 0 0,1,2,3,4 frac=0.5    > results/logs/log_f50.txt 2>&1
bash scripts/make_figures.sh
