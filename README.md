# Surrogate model for regional satellite constellation coverage

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22925380.svg)](https://doi.org/10.5281/zenodo.22925380)

Master thesis code, FAPS, FAU Erlangen-Nürnberg.

A fast machine learning surrogate that predicts coverage %, mean gap and max gap
for every 1° cell over Europe (35–72°N, 10°W–40°E) directly from constellation
design parameters. Labels come from an SGP4 pipeline with a 10° elevation mask
over a 30-day window with a 2 min step.

## Files

**Synthetic training data and model**

| file | what it does |
|---|---|
| `generate_cells.py` | builds the synthetic training set (500 designs × 1,938 cells) from four sampling groups (walker, rgt, lfc, molniya) |
| `common.py` | shared settings, derived orbital features and the two-stage gap model |
| `train_surrogate.py` | grouped 5-fold accuracy, max gap comparison, leave-one-family-out, runtime |
| `gap_breakdown.py` | gap errors split by regime and family |
| `learning_curve.py` | accuracy vs number of training designs |
| `verify_physics.py` | checks the elevation math against Skyfield |
| `timestep_sensitivity.py` | checks how labels change at 2 min / 1 min / 30 s steps |

**Real constellation benchmark**

| file | what it does |
|---|---|
| `download_tles.py` | downloads TLEs for 9 real constellations from CelesTrak and keeps satellites inside an altitude/inclination band per constellation |
| `build_real_benchmark.py` | labels them on the same grid, mask, window length and step as the synthetic data |
| `evaluate_real_anchors.py` | tests the trained surrogate on the real constellations |

**Data in the repo**

| file | what it is |
|---|---|
| `9_satellite.csv` | the TLE snapshot used in the thesis, 5,169 satellites, epochs 17–28 May 2026 |
| `constellations.csv` | constellation metadata and sources |
| `coverage_benchmark.csv` | real benchmark labels (9 constellations × 1,938 cells) |

## Setup

```
pip install -r requirements.txt
```

## Run order

```
python generate_cells.py            # writes training_data1.csv (a few hours)
python verify_physics.py
python timestep_sensitivity.py
python train_surrogate.py           # or one part: acc, maxgap, lfo, bench
python gap_breakdown.py
python learning_curve.py            # optional arg: number of repeats, default 3
python build_real_benchmark.py      # uses 9_satellite.csv
python evaluate_real_anchors.py
```

Only run `download_tles.py` if you want a fresh snapshot. CelesTrak serves only
current TLEs, so it will give different satellites than the thesis used.

## Saving run outputs

Save every run so the thesis numbers can be traced back:

```
mkdir -p results
python train_surrogate.py | tee results/train_surrogate.txt
python gap_breakdown.py | tee results/gap_breakdown.txt
python learning_curve.py | tee results/learning_curve.txt
python evaluate_real_anchors.py | tee results/real_anchors.txt
```

## Data not in the repo

`training_data1.csv` is about 115 MB, above GitHub's 100 MB limit.
Download it from Zenodo: https://doi.org/10.5281/zenodo.22925380
(md5 `b822bcfb78b1295cbb6e153e13ffe4ec`), or regenerate it with `generate_cells.py`.

## Notes

- validation is always split by design, so no grid cell of one design is in both train and test
- gaps are uncovered runs inside the 30-day window, including runs touching its start or end;
  max gap = the longest one, so a cell with no access in the window gets exactly 43,200 min
- in a small sensitivity test (88 cells, 10 days, one design per group) the 2 min step changed coverage and max gap
  very little, but region-averaged mean gap for the rgt design fell from 50.9 to 39.8 min at 30 s (see `timestep_sensitivity.py`)
- the four sampling groups are not four distinct geometries: `lfc` uses the same placement formula as `walker`
  (a walker-equivalent subset with different sampling ranges), and `rgt` designs are single-plane circular orbits at
  an integer revs-per-day ratio without the J2 repeat condition, so their ground tracks drift a few degrees per cycle
- no SGP4 propagation errors occurred for any of the 500 designs over the 30-day window (checked at 10 min steps)
- fed identical satellites, `build_real_benchmark.py` and `generate_cells.py` agree within 0.01 pp coverage and give the same max gaps
- the synthetic run starts 20 May 2026, the real one 25 May 2026 (close to the TLE epochs);
  both use a 30-day window and 2 min step. the effect of this 5-day offset was not tested
- rerunning `build_real_benchmark.py` on `9_satellite.csv` reproduces `coverage_benchmark.csv` exactly
  (checked on 8 constellations over 60 cells; Starlink needs more memory than the test machine had)
- the real window (25 May – 24 June 2026) starts before most LEO TLE epochs (26–28 May), so those are
  propagated a few days backward and ~27 days forward; SGP4 accuracy drops over such spans, so the labels
  are model estimates, not measured service
- only Globalstar falls within the training ranges of altitude, inclination and satellite count, and even
  then its plane layout and phasing are not given to the model; treat all 9 as tests outside the sampled design space
- `mean_latency_ms` is only the round-trip light time to the nearest visible satellite, not network latency,
  and the surrogate does not predict it
- the "Starlink Shell 1" filter (52–54°) also picks up other shells near 53°, so it holds more satellites than shell 1 alone
- the earlier OrbitPy prototype is kept under the git tag `orbitpy-prototype`
