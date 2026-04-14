"""Generate the full 500-sample Phase 1 LEO training dataset.

Run this overnight:
    python src/run_generate_500.py
"""
from dataset_generator import generate_dataset

generate_dataset(num_samples=500, output_csv="data/leo_coverage_500.csv")
