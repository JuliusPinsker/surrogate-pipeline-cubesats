#!/usr/bin/env bash
# ============================================================
#  run.sh — Build and run the OrbitPy coverage pipeline
#
#  Usage (from WSL or Linux terminal):
#    ./run.sh              # build + run integration test
#    ./run.sh test         # same as above
#    ./run.sh generate     # build + run dataset generator
#    ./run.sh build        # build only
#    ./run.sh shell        # open a bash shell in the container
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

IMAGE_NAME="orbitpy-pipeline"

# ---- Build ----
build() {
    echo "============================================"
    echo " Building Docker image: ${IMAGE_NAME}"
    echo "============================================"
    docker build -t "${IMAGE_NAME}" .
}

# ---- Run integration test ----
run_test() {
    build
    echo ""
    echo "============================================"
    echo " Running integration test"
    echo "============================================"
    docker run --rm \
        -v "$(pwd)/data:/app/data" \
        "${IMAGE_NAME}" \
        python src/run_test.py
}

# ---- Run dataset generator ----
run_generate() {
    build
    echo ""
    echo "============================================"
    echo " Running dataset generator"
    echo "============================================"
    docker run --rm \
        -v "$(pwd)/data:/app/data" \
        "${IMAGE_NAME}" \
        python src/dataset_generator.py
}

# ---- Interactive shell ----
run_shell() {
    build
    echo ""
    echo "============================================"
    echo " Opening interactive shell"
    echo "============================================"
    docker run --rm -it \
        -v "$(pwd)/data:/app/data" \
        -v "$(pwd)/src:/app/src" \
        "${IMAGE_NAME}" \
        /bin/bash
}

# ---- Main ----
case "${1:-test}" in
    build)
        build
        ;;
    test)
        run_test
        ;;
    generate)
        run_generate
        ;;
    shell)
        run_shell
        ;;
    *)
        echo "Usage: $0 {build|test|generate|shell}"
        exit 1
        ;;
esac
