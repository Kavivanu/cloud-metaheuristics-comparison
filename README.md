# Cloud resource allocation: controlled comparison of nine metaheuristics

Static batch assignment of independent tasks to heterogeneous VMs. CPU-only, NumPy/SciPy, no GPU.

Python 3.13, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, Matplotlib 3.11.2.

- `cloudlb.py`  simulator, fitness (ratio-normalised weighted sum), 9 algorithms, seed scheme
- `run_all.py`  runs 9 settings x 9 algorithms x 30 runs -> `results.jsonl` (2430 rows)
- `extras.py`, `extras2.py`  PSO-SA temperature test, GA-GWO check, random search, generational GA
- `analyze.py`  means, Holm-corrected Mann-Whitney tests, Cohen's d, Kendall tau, ablation -> `analysis.json`
- `figs.py`  figures (300 dpi, grey-scale)

Seeds: instance `default_rng(42)`; run seed = 1000*(run+1) + stable_hash(name) % 997.
Run: `python run_all.py && python extras.py && python extras2.py && python analyze.py && python figs.py`
Run all commands from inside this folder; paths are relative. `analyze.py` expects the MATLAB file `results_5algo_matlab.mat` in the same folder (cross-check only).
