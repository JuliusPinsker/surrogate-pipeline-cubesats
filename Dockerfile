# ============================================================
# Dockerfile for the OrbitPy Regional Coverage Pipeline
#
# OrbitPy requires Python 3.8 and a Unix build toolchain.
# The install chain is:
#   1. instrupy  (pip install -e .)  — needs lowtran which needs gfortran
#   2. orbitpy   (includes propcov C++ submodule, built via make)
#
# Key version pins:
#   - numpy<1.24  (lowtran uses numpy.distutils which was deprecated in 1.24)
#   - setuptools<60  (required for numpy.distutils compatibility)
# ============================================================
FROM python:3.8-slim-bullseye

LABEL maintainer="babua"
LABEL description="OrbitPy regional coverage pipeline"

# ---- System dependencies ----
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        g++ \
        gfortran \
        cmake \
        make \
        git \
        && rm -rf /var/lib/apt/lists/*

# ---- Python base packages ----
# Pin setuptools<60 and numpy<1.24 to keep numpy.distutils working
# (lowtran 2.4.1 depends on numpy.distutils)
RUN pip install --no-cache-dir --upgrade pip wheel && \
    pip install --no-cache-dir "setuptools<60" && \
    pip install --no-cache-dir "numpy<1.24"

# ---- Install InstruPy (dependency of OrbitPy) ----
RUN git clone https://github.com/EarthObservationSimulator/instrupy.git /tmp/instrupy && \
    cd /tmp/instrupy && \
    pip install -e . && \
    cd / && rm -rf /tmp/instrupy/.git

# ---- Install OrbitPy (includes propcov C++ extension) ----
RUN git clone --recursive https://github.com/EarthObservationSimulator/orbitpy.git /tmp/orbitpy && \
    cd /tmp/orbitpy && \
    make install && \
    cd / && rm -rf /tmp/orbitpy/.git

# ---- Pipeline dependencies (pandas, scipy may already be installed, ensure they are) ----
# skyfield is required by orbitpy.util but not listed in orbitpy's setup.py
RUN pip install --no-cache-dir pandas scipy skyfield

# ---- Copy pipeline code ----
WORKDIR /app
COPY src/ /app/src/
COPY config/ /app/config/

# Create data directory for outputs
RUN mkdir -p /app/data

# ---- Smoke test: verify OrbitPy imports ----
RUN python -c "from orbitpy.mission import Mission; print('OrbitPy import OK')"

# ---- Default: run the integration test ----
CMD ["python", "src/run_test.py"]
