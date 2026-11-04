# Figures of the thesis

Every figure that is computed from the data is made by one of the scripts below. Run them from the
repository root, for example `python analysis/fig_ch6_results.py`. The figures are written to
`analysis/output/` as PDF (for LaTeX) and PNG (for slides). No number in these scripts is typed in
by hand: they read the dataset, the result files of `run_all.sh` and the files in `analysis/output/`.

Run `./run_all.sh` (at least the parts `learning_curve`, `real_anchors`, `global_generalisation`,
`ch6_oof_predictions`, `ch6_spatial_and_design_errors` and `ch6_permutation_grouped`) before the
Chapter 6 figures.

| Script | Figures | What it shows | Reads |
|---|---|---|---|
| `plot_style.py` | – | Shared colours, markers and fonts (DIN 461 axes) | – |
| `fig_ch2_europe_region.py` | `europe_region` | Map of Europe with the analysis region 35–72° N, 10° W–40° E | – |
| `fig_ch2_ground_tracks.py` | `ground_tracks` | 24 h ground tracks of a Molniya-type and a repeat-ground-track orbit, Europe marked | – |
| `fig_ch4_design_space.py` | `design_space` | The 500 sampled designs: altitude vs inclination and satellites per design | dataset |
| | `rgt_shift` | Shift of the repeat ground track per repeat cycle at each step of the construction | dataset, generator |
| `fig_ch6_error_histogram.py` | `coverage_error_hist` | Distribution of the coverage errors per sampling group | `oof.npy` |
| `fig_ch6_results.py` | `design_coverage` | Labelled vs predicted mean coverage of every design, out-of-fold | `design_level.csv` |
| | `learning_curve` | R² on 100 test designs for 50 to 400 training designs | `results/learning_curve.csv` |
| | `benchmark_coverage` | Labelled vs predicted coverage of the nine operational constellations | `results/benchmark_predictions.csv` |
| | `global_grid` | Errors of the three targets in the five parts of the global grid | `results/global_grid_predictions.csv` |
| `fig_ch6_errors.py` | `lat_profiles` | Coverage along latitude for three held-out designs | `oof.npy`, `design_level.csv` |
| | `lat_error` | Errors and share of points without access per row of latitude | `oof.npy` |
| | `importance` | Grouped permutation importance for the three targets | `permutation_grouped.csv` |
| | `design_error` | Coverage error of every design against inclination and satellites | `design_level.csv` |

The two Chapter 2 maps need cartopy (`pip install cartopy`) and download the Natural Earth
coastlines on their first run. The ground tracks are those of the first satellite of a repeat-ground-track
design (ratio 14/1) and of a Molniya design of the dataset, built by `generate_cells.py`.

Font: `plot_style.py` asks for Arial first and falls back to Liberation Sans (same letter widths) where
Arial is not installed, for example on Linux. The figures in the thesis must be made on a machine with
Arial (Windows or macOS) so that the PDFs embed Arial; check under File > Properties > Fonts in a PDF reader.

Images in the thesis that are not made by these scripts:

| Image | Note |
|---|---|
| `Orbital Coverage and Learning Network.png` | Cover illustration, generated with ChatGPT (source given in the thesis) |
| `LogoFAPS`, `BalkenFAPSGruen` | Logo and bar of the FAPS thesis template |
