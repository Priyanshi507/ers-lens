# Observability atlas solves on Kaggle (free T4)

Nine solver laps (0 to 4 MJ) for each of the 17 circuits the Gauge did not solve; China, Japan and
Hungary reuse results/gauge. Each circuit's file is saved as soon as it is done, and a re-run keeps the
files already made, so a session that stops can be started again with the same cell.

GPU T4, Internet on. Run 1:

```
%cd /kaggle/working
!rm -rf ers-lens
!git clone -q -b pu-health-labels https://github.com/Priyanshi507/ers-lens.git
%cd ers-lens
!git log --oneline -1
!pip install -q -U "jax[cuda12]==0.11.2" cupy-cuda12x
!ERSLENS_DP_BACKEND=cuda PYTHONPATH=src python scripts/atlas.py levels "Abu Dhabi Grand Prix" Australia Austria "Azerbaijan Grand Prix" "Barcelona Grand Prix" Belgium "British Grand Prix" Canada "Italian Grand Prix"
!mkdir -p /kaggle/working/out && cp results/atlas/*_levels.npz /kaggle/working/out/
!cd /kaggle/working && zip -qr atlas_levels_1.zip out
```

Run 2, in the same session (or a new one: the clone and install lines first):

```
!ERSLENS_DP_BACKEND=cuda PYTHONPATH=src python scripts/atlas.py levels "Las Vegas Grand Prix" "Mexico City Grand Prix" Miami "Monaco Grand Prix" "Qatar Grand Prix" "Singapore Grand Prix" "Spanish Grand Prix" "United States Grand Prix"
!mkdir -p /kaggle/working/out && cp results/atlas/*_levels.npz /kaggle/working/out/
!cd /kaggle/working && zip -qr atlas_levels_2.zip out
```

Every line printed should end in "ok". Download both zips from the Output panel. On the Mac, in
~/projects/ers-lens:

```
mkdir -p results/atlas
unzip -oj ~/Downloads/atlas_levels_1.zip -d results/atlas
unzip -oj ~/Downloads/atlas_levels_2.zip -d results/atlas
python scripts/atlas.py table
```
