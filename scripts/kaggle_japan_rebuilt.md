# Japan on the rebuilt track, with China as the check (Kaggle, GPU T4 x2)

Plan: research log, 2026-12-22. Accelerator "GPU T4 x2", Internet on. Twenty solves, about ten minutes: in the original
runs Japan's ten took one minute and China's ten about ten.

Cell 1:
```
%cd /kaggle/working
!rm -rf ers-lens
!git clone -q -b pu-health-labels https://github.com/Priyanshi507/ers-lens.git
%cd ers-lens
!git log --oneline -1
!pip install -q -U "jax[cuda12]==0.11.2" cupy-cuda12x
!nvidia-smi -L
```

Cell 2:
```
%%bash
cd /kaggle/working/ers-lens
export ERSLENS_DP_BACKEND=cuda PYTHONPATH=src XLA_PYTHON_CLIENT_PREALLOCATE=false
CUDA_VISIBLE_DEVICES=0 python scripts/fia_fix.py --cars original --caps 250 350 --out results/japan_rebuilt/race --events China Japan > /kaggle/working/jp_race.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/forecast_2027.py --out results/japan_rebuilt/forecast --events China Japan > /kaggle/working/jp_forecast.log 2>&1 &
wait
tail -n 3 /kaggle/working/jp_race.log; tail -n 3 /kaggle/working/jp_forecast.log
python scripts/japan_rebuilt.py
cp /kaggle/working/jp_*.log results/japan_rebuilt/
zip -qr /kaggle/working/japan_rebuilt.zip results/japan_rebuilt
ls -lh /kaggle/working/japan_rebuilt.zip
```
