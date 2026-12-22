# CLAUDE.md

## What this is

Code for "Utilizing a Malfunctioning 3D Printer by Modeling Its Dynamics with Machine Learning" (Caballero, Piękos,
Feron, Schmidhuber, ICRA 2024). A printer axis is corrupted so that a unit step at position x moves by a wrong amount.
A regression model is fitted on ONE observed trajectory of a corrupted printer, then used to choose the controls
(-3..3 per axis) that keep the print close to the wanted shape. Classical models only (random forest, LightGBM),
no neural network. Python, CPU only.

## Layout

- `src/evaluate.py` - entry point: for each CSV (one printer body with its own pair of corruptions) fits the model on
  the longest trajectory, plans up to 3 randomly chosen trajectories, prints them on the simulator and reports the RMSE;
  ABRMSE is the mean over the files.
- `src/models/simple_ml.py` - `Naive`, `Oracle`, `DirectRandomForest` (rf), `IndependentRandomForest`,
  `DirectLightGBM` (lgb), `IndependentLightGBM`.
- `src/Simulator.py` - digital twin: per-corruption table of real step sizes (`data/simulation/add_dudw_data.mat`).
- `get_data.sh` - downloads the 1000-file dataset (490 MB zip, 2.7 GB unpacked) to `data/dataset`.

CSV columns: body, corruption x, corruption y, trajectory, then for x and for y: ideal, real, control, next ideal,
next real position.

## Run (upstream)

```bash
bash get_data.sh
export PYTHONPATH=.
python src/evaluate.py --model naive   # the README omits the required --model
```

## Docker (replication)

- `Dockerfile` (`python:3.11-slim`, pinned `requirements.txt`), non-root, CPU only; usage in its header.
- `docker/run_demo.py` - checks the simulator against the recorded data, runs the models in parallel, prints the
  ABRMSE table and `[demo] RESULT: PASS|FAIL`. `FILES=50` by default, `FILES=0` for all 1000.
- `docker/run_upstream.py` - runs the unmodified `src/evaluate.py` with a sorted file list and, unless
  `FAST_FOREST=0`, a cache of random-forest predictions (same numbers, faster).
