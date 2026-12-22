# Every other Japan solve on the rebuilt track (Kaggle, GPU T4 x2)

Plan: research log, 2026-12-22. Accelerator "GPU T4 x2", Internet on. About 25 minutes. If the session stops, run only
Cell 2 again: finished solves are kept.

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
R=results/japan_rebuilt/rest
F="python scripts/fia_fix.py"
( export CUDA_VISIBLE_DEVICES=0
  $F --cars original --caps 250 350 --lift-coast --out $R/lift_coast --events China Japan
  $F --cars original --caps 250 350 --push-lap --out $R/push --events China Japan
  $F --cars original --caps 250 350 --quali-rules --out $R/neutral --events Japan
  $F --cars original --caps 250 350 --altitude --out $R/altitude --events Japan
  $F --cars low --caps 250 350 --out $R/car_low --events Japan
  $F --cars high --caps 250 350 --out $R/car_high --events Japan
  $F --cars original --caps 350 --recharge-mj 8.5 --out $R/price_85 --events Japan
  $F --cars original --caps 350 --recharge-mj 8.0 --out $R/price_80 --events Japan
) > /kaggle/working/jp_rest0.log 2>&1 &
( export CUDA_VISIBLE_DEVICES=1
  for L in 50 55 60 65 70 75 80 85 90; do
    $F --push-lap --cars original --caps 350 --recharge-mj ${L:0:1}.${L:1:1} --out $R/advisor/q_$L --events Japan
  done
  python scripts/forecast_2027.py --lift-coast --out $R/forecast_lc --events Japan
) > /kaggle/working/jp_rest1.log 2>&1 &
wait
grep -hE "Error|error:" /kaggle/working/jp_rest0.log /kaggle/working/jp_rest1.log | grep -v "Jax plugin\|JaxRuntimeError\|AttributeError"
echo "solves: $(cat /kaggle/working/jp_rest0.log /kaggle/working/jp_rest1.log | grep -cE '^(China|Japan) .*lap ') of 35"
python scripts/japan_rebuilt.py --tree /kaggle/working/tree
cp /kaggle/working/jp_rest*.log $R/
zip -qr /kaggle/working/japan_rest.zip $R
ls -lh /kaggle/working/japan_rest.zip
```
