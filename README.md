# Surrogate model for regional satellite constellation coverage

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23933358.svg)](https://doi.org/10.5281/zenodo.23933358)

Master thesis code, FAPS, FAU Erlangen-Nürnberg.

A fast machine learning surrogate that predicts coverage %, mean gap and max gap
for every 1° cell over Europe (35–72°N, 10°W–40°E) directly from constellation
design parameters. Labels come from an SGP4 pipeline with a 10° elevation mask
over a 30-day window with a 2 min step.

The first draft of the thesis (October 2026) used an earlier version of the generator and
`training_data1.csv`. That state is kept under the git tag `draft-october-2026`. The current
code and `training_data2.csv` belong to the revised thesis.

## Files

**Synthetic training data**

| file | what it does |
|---|---|
| `generate_cells.py` | builds the synthetic training set (500 designs × 1,938 cells) from four sampling groups (walker, rgt, molniya, lfc) and labels it with SGP4 |

What the four groups are, as implemented:

- `walker`: circular Walker delta patterns T/P/F; altitude, inclination, planes, satellites and the phasing F are all
  dimensions of one Latin hypercube
- `rgt`: common-ground-track constellations after Shin et al. (2021). the semi-major axis comes from the
  J2 repeat condition for N revolutions in D nodal days, is converted to the Kozai mean motion that sgp4 expects and
  refined until the ascending crossing of the first satellite moves less than 1e-4 deg per repeat cycle; the first
  satellite is placed over a target point inside the region at the epoch and the others follow on the same track
- `molniya`: 63.4°, argument of perigee 270°, two revolutions per nodal day with the same J2 repeat condition, so the
  apogee longitudes stay fixed; the apogee of the first satellite is placed at a sampled longitude inside the region.
  all satellites share one plane and are spaced evenly in mean anomaly
- `lfc`: two-dimensional lattice flower parameters N_o, N_so, N_c on circular orbits. on circular orbits this is the
  same placement rule as `walker` (a Walker-equivalent set with other ranges), so the four groups cover three geometries

Every group is exactly one complete Latin hypercube (seed 42); whole numbers use equal-width bins, so the end values
are drawn as often as the others.

**Surrogate and evaluation**

| file | what it does |
|---|---|
| `common.py` | shared settings, raw and derived features, folds, the two-stage gap model, the chosen settings |
| `tune.py` | nested choice of feature representation and tree depth (3 inner folds inside each of the 5 outer training folds), writes `results/tuning.json` |
| `train_surrogate.py` | parts `acc` (held-out designs, xgboost and random forest), `gaps` (single vs two-stage for both gaps), `lgo` (leave one sampling group out), `bench` (runtime) |
| `gap_breakdown.py` | gap errors split by regime and sampling group |
| `learning_curve.py` | accuracy vs number of training designs |
| `global_generalisation.py` | 20 new designs labelled on a global 5° grid, errors inside and outside the training region |
| `verify_physics.py` | checks the elevation math against Skyfield for a circular, a molniya and an rgt satellite |
| `timestep_sensitivity.py` | checks how labels change at 2 min / 1 min / 30 s steps |
| `run_all.sh` | runs every evaluation and analysis in order and writes `results/` |
| `analysis/` | the checks and figures of the thesis chapters, see `analysis/README.md` and `analysis/FIGURES.md` |

**Real constellation benchmark**

| file | what it does |
|---|---|
| `download_tles.py` | downloads TLEs for 9 real constellations from CelesTrak and keeps satellites inside an altitude/inclination band per constellation; also writes `constellations.csv` |
| `build_real_benchmark.py` | labels them on the same grid, mask, window length and step as the synthetic data |
| `evaluate_real_anchors.py` | tests the trained surrogate on the real constellations; the number of planes is counted from the nodes |

**Data in the repo**

| file | what it is |
|---|---|
| `9_satellite.csv` | the TLE snapshot used in the thesis, 5,169 satellites, epochs 17–28 May 2026 |
| `constellations.csv` | one row per constellation with its documented design (altitude, inclination, planes, Walker notation) and the source of that information, written by `download_tles.py`. it is documentation only: no script reads it, and the plane count used in the benchmark is computed from the TLEs |
| `coverage_benchmark.csv` | real benchmark labels (9 constellations × 1,938 cells) |
| `results/` | the output of the evaluation run used in the thesis: one text file per part, `run_log.txt` with start, end and return code of every part, `environment.txt` with the software versions and the md5 of the dataset, `tuning.json` and the prediction files |

## Setup

```
pip install -r requirements.txt
```

The thesis run used Python 3.13 with numpy 2.4.4, pandas 3.0.2, scipy 1.17.1, sgp4 2.27,
skyfield 1.55, xgboost 3.2.0 and scikit-learn 1.8.0 (see `results/environment.txt`).

## Run order

```
python generate_cells.py      # writes training_data2.csv (several hours on two cores, resumes if interrupted)
./run_all.sh                  # every evaluation, output in results/ (several hours on two cores)
./run_all.sh tuning accuracy  # or only some parts, appended to results/run_log.txt
```

Only run `download_tles.py` if you want a fresh snapshot. CelesTrak serves only
current TLEs, so it will give different satellites than the thesis used.

## Data not in the repo

`training_data2.csv` is larger than GitHub's 100 MB limit.
Download it from Zenodo: https://doi.org/10.5281/zenodo.23933358
(md5 `5f71768e61e06161380e3729b41d2bad`), or regenerate it with `generate_cells.py`.
The dataset of the first draft, `training_data1.csv`, stays available at
https://doi.org/10.5281/zenodo.22925380 (md5 `b822bcfb78b1295cbb6e153e13ffe4ec`).

## Notes

- validation is always split by design, so no grid cell of one design is in both train and test
- the depth and the feature representation are chosen inside the training folds only (`tune.py`), so the test folds
  behind the reported scores never take part in a choice. to keep this affordable the inner folds use every second
  latitude and longitude of each design (494 of 1,938 cells)
- gaps are uncovered runs inside the 30-day window, including runs touching its start or end;
  a cell with no access in the window gets exactly 43,200 min for both gap labels, so both gap targets use the
  two-stage model (classifier for "no access", regressor for the rest)
- in a small sensitivity test (88 cells, 10 days, one design per group) the 2 min step changes coverage and max gap
  very little, but the mean gap of designs with many short passes is longer than at 30 s (see `timestep_sensitivity.py`)
- the synthetic run starts 20 May 2026, the real one 25 May 2026 (close to the TLE epochs);
  both use a 30-day window and 2 min step. the effect of this 5-day offset was not tested
- only Globalstar falls within the training ranges of altitude, inclination and satellite count; treat the other
  8 as tests outside the sampled design space
- the plane count of the real constellations is counted from the nodes (moved to the window start with the J2 rate,
  cut at half the documented plane spacing, single stray satellites not counted). it gives the documented counts for
  Globalstar, GPS, Galileo, GLONASS, Iridium NEXT and OneWeb; Starlink's planes cannot be separated this way, so it
  stays empty, as for Planet and Spire
- `mean_latency_ms` is only the round-trip light time to the nearest visible satellite, not network latency,
  and the surrogate does not predict it
- the "Starlink Shell 1" filter (52–54°) also picks up other shells near 53°, so it holds more satellites than shell 1 alone
- the earlier OrbitPy prototype is kept under the git tag `orbitpy-prototype`
