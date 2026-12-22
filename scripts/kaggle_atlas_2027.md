# 2027 observability atlas on Kaggle (GPU T4 x2)

Ten solver laps (0 to 4.5 MJ) for each of 20 circuits and both ends of the unknown deployment curves: 400
solves, one curve per GPU. Accelerator "GPU T4 x2", Internet on, Persistence "Files only". If the session
stops, run Cell 1 again without its `rm` line, then Cell 2: finished circuits are kept.

Cell 1:

```
%cd /kaggle/working
!rm -rf ers-lens
!git clone -q -b pu-health-labels https://github.com/Priyanshi507/ers-lens.git
%cd ers-lens
!git log --oneline -1
!pip install -q -U "jax[cuda12]==0.11.2" cupy-cuda12x
```

Cell 2:

```
%%bash
cd /kaggle/working/ers-lens
export ERSLENS_DP_BACKEND=cuda PYTHONPATH=src
CUDA_VISIBLE_DEVICES=0 python scripts/atlas_2027.py levels --curve t280 >> /kaggle/working/a27_t280.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/atlas_2027.py levels --curve none >> /kaggle/working/a27_none.log 2>&1 &
wait
grep -c ", ok$" /kaggle/working/a27_t280.log /kaggle/working/a27_none.log
grep "NOT ok\|Error" /kaggle/working/a27_t280.log /kaggle/working/a27_none.log
cp /kaggle/working/a27_*.log results/atlas_2027/
cd results/atlas_2027 && zip -q /kaggle/working/atlas_2027.zip *.npz a27_*.log && ls -lh /kaggle/working/atlas_2027.zip
```

Both counts should be 200 and no line should say "NOT ok". On the Mac, in ~/projects/ers-lens:

```
mkdir -p results/atlas_2027
unzip -o ~/Downloads/atlas_2027.zip -d results/atlas_2027
python scripts/atlas_2027.py table
```
