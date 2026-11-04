# makes every data figure of the thesis in one go and copies the PDFs into analysis/output/thesis_figures,
# ready to replace the files of the same name in the LaTeX project.
# run from the repository root:  python analysis/make_figures.py
# needs: training_data2.csv in the root, results/ (part of the repository) and the files that
# ch6_oof_predictions.py, ch6_spatial_and_design_errors.py and ch6_permutation_importance_grouped.py
# write to analysis/output (oof.npy, design_level.csv, permutation_grouped.csv)
import shutil, subprocess, sys
from pathlib import Path
import matplotlib.font_manager as fm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "output"
font = fm.findfont("Arial", fallback_to_default=False) if any(f.name == "Arial" for f in fm.fontManager.ttflist) else None
print("Arial found:" if font else "WARNING: Arial is not installed, the figures will use a fallback font", font or "")
missing = [f for f in ("oof.npy", "design_level.csv", "permutation_grouped.csv") if not (OUT / f).exists()]
if missing or not (ROOT / "training_data2.csv").exists():
    sys.exit(f"missing input files: {missing + ([] if (ROOT / 'training_data2.csv').exists() else ['training_data2.csv'])}")

scripts = ["fig_ch2_europe_region.py", "fig_ch2_ground_tracks.py", "fig_ch4_design_space.py",
           "fig_ch6_error_histogram.py", "fig_ch6_results.py", "fig_ch6_errors.py"]
for s in scripts:
    print("running", s)
    subprocess.run([sys.executable, str(ROOT / "analysis" / s)], cwd=ROOT, check=True)

names = ["europe_region", "ground_tracks", "design_space", "rgt_shift", "coverage_error_hist", "design_coverage",
         "learning_curve", "benchmark_coverage", "global_grid", "lat_profiles", "lat_error", "importance", "design_error"]
dest = OUT / "thesis_figures"
dest.mkdir(exist_ok=True)
for n in names:
    shutil.copy(OUT / f"{n}.pdf", dest / f"{n}.pdf")
print(f"done: {len(names)} PDFs in {dest}")
