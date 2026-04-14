# Regional Coverage Pipeline

Satellite constellation coverage analysis using OrbitPy — computes coverage percentage,
maximum gap, and mean revisit time over a configurable ground region.

## Quick Start (Docker + WSL)

### Prerequisites
- Docker installed and running in WSL
- WSL2 with Ubuntu (or any Linux distro)

### 1. Run the integration test
```bash
cd /mnt/c/Users/babua/OneDrive/Desktop/masterthesis/surrogate-project/regional-coverage-pipeline
chmod +x run.sh
./run.sh test
```

This builds the Docker image (Python 3.8 + OrbitPy) and runs a 6-satellite test
over Europe. You should see `PIPELINE TEST PASSED` at the end.

### 2. Generate a dataset
```bash
./run.sh generate
```

This runs Latin Hypercube sampling across orbital parameters and writes results to
`data/coverage_dataset.csv`.

### 3. Interactive development
```bash
./run.sh shell
# Inside the container:
python src/run_test.py
python src/dataset_generator.py
```

## Alternative: Docker Compose
```bash
docker-compose up pipeline        # run integration test
docker-compose --profile generate up generate  # run dataset generation
```

## Pipeline Files

| File | Purpose |
|------|---------|
| `src/region_config.py` | Region parameters (lat/lon bounds, grid resolution, epoch) |
| `src/constellation_builder.py` | Build satellite constellation from orbital elements |
| `src/orbitpy_runner.py` | Construct and execute OrbitPy Mission for GRID COVERAGE |
| `src/metric_calculator.py` | Parse OrbitPy access files, compute coverage metrics |
| `src/dataset_generator.py` | LHS sampling + batch simulation → CSV dataset |
| `src/run_test.py` | End-to-end integration test |

## Sampling Ranges

| Parameter | Range | Notes |
|-----------|-------|-------|
| SMA | 6,778 – 26,600 km | LEO (~400 km) to Molniya (~26,600 km) |
| Eccentricity | 0.0 – 0.74 | Circular to highly elliptical; clamped for perigee safety |
| Inclination | 0° – 130° | Equatorial to retrograde/SSO |
| Satellites | 3 – 50 | |
| Planes | 1 – 10 | Adjusted for even distribution |
| AoP | 0° – 360° | |

**Safety:** Eccentricity is automatically clamped so perigee altitude stays above 200 km.

## Output Metrics

- **coverage_pct**: Percentage of grid points accessed at least once
- **max_gap_min**: Longest time any grid point goes without coverage (minutes)
- **mean_revisit_min**: Average gap duration across all grid points (minutes)

## Simulation Settings

- **Duration**: 1 day (configurable via `region_config.py`)
- **Grid resolution**: 2° (configurable)
- **Region**: Europe (45–70°N, -10 to 40°E)
- **Propagator**: J2 analytical, 60s step size
- **Sensor**: Basic circular FOV, 25° diameter, nadir-pointing
