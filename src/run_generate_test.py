"""Quick 10-sample sanity check to verify parameter ranges produce good spread.

Run this first before the big 500-sample generation:
    python src/run_generate_test.py
"""
from dataset_generator import generate_dataset

df = generate_dataset(num_samples=10, output_csv="data/leo_coverage_test_10.csv")

print("\n" + "=" * 60)
print("SANITY CHECK: coverage_pct distribution")
print("=" * 60)
if len(df) > 0:
    cov = df["coverage_pct"]
    print("  min    = {:.2f}%".format(cov.min()))
    print("  max    = {:.2f}%".format(cov.max()))
    print("  mean   = {:.2f}%".format(cov.mean()))
    print("  median = {:.2f}%".format(cov.median()))
    print("  std    = {:.2f}%".format(cov.std()))
    print("\n  All values:")
    for i, val in enumerate(cov.values):
        print("    sample {:2d}: {:.2f}%".format(i + 1, val))

    # Check for clustering
    num_at_zero = (cov == 0.0).sum()
    num_at_hundred = (cov == 100.0).sum()
    print("\n  Clustering check:")
    print("    At 0%:   {} / {}".format(num_at_zero, len(cov)))
    print("    At 100%: {} / {}".format(num_at_hundred, len(cov)))

    if num_at_zero + num_at_hundred > len(cov) * 0.5:
        print("  WARNING: More than half of samples are at extremes (0% or 100%)!")
        print("  The parameter ranges may need further tuning.")
    else:
        print("  OK: Good spread of coverage values for ML training.")
else:
    print("  No successful samples — check logs above.")
