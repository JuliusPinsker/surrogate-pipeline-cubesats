# Figures of the thesis

Every figure that is computed from the data is made by one of the scripts below.
Put these files in the `analysis/` folder of the repository and run them from the repository root,
for example `python analysis/fig_ch6_results.py`. The figures are written to `analysis/output/`
as PDF (for LaTeX) and PNG (for slides).

Run `ch6_oof_predictions.py` and `ch6_spatial_and_design_errors.py` first, because the Chapter 6
figures read their outputs (`oof.npy` and `design_level.csv`).

| Script | Figures | What it shows |
|---|---|---|
| `plot_style.py` | – | Shared colours, markers and fonts, used by the data figures |
| `fig_ch3_europe_region.py` | `europe_region` | Map of Europe with the analysis region 35–72° N, 10° W–40° E |
| `fig_ch3_ground_tracks.py` | `ground_tracks` | 24 h ground tracks of a Molniya-type and a repeat-ground-track orbit, Europe marked |
| `fig_ch4_design_space.py` | `design_space` | The 500 sampled designs: altitude vs inclination and satellites per design |
| | `rgt_shift` | Westward shift of the RGT ground track after one repeat cycle, against inclination |
| `fig_ch6_results.py` | `learning_curve` | R² on 100 test designs for 50 to 400 training designs |
| | `design_coverage` | Labelled vs predicted mean coverage of every design, out-of-fold |
| | `benchmark_coverage` | Labelled vs predicted coverage of the nine real constellations |
| `fig_ch6_errors.py` | `lat_profiles` | Coverage along latitude for three held-out designs |
| | `lat_error` | Errors and share of points without access per row of latitude |
| | `importance` | Grouped permutation importance for the three targets |
| | `design_error` | Coverage error of every design against inclination and satellites |
| `fig_ch6_error_histogram.py` | `coverage_error_hist` | Distribution of the coverage errors per sampling group |

The learning curve, the benchmark and the importance figures take their numbers from the result
files (`results/learning_curve.txt`, `results/real_anchors.txt`) and from
`ch6_permutation_importance_grouped.py`; the values are written in the scripts.

The two Chapter 3 maps need cartopy (`pip install cartopy`) and download the Natural Earth
coastlines on their first run. They write their PDF into the folder they are run from.
The ground-track orbits are representative examples of the Molniya and RGT families, not
designs taken from the dataset.

Images in the thesis that are not made by these scripts:

| Image | Note |
|---|---|
| `Orbital Coverage and Learning Network.png` | Cover illustration |
| `LogoFAPS`, `BalkenFAPSGruen` | Logo and bar of the FAPS thesis template |
