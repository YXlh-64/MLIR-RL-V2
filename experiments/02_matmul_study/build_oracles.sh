#!/usr/bin/env bash
# Build the pinned primary oracle locally; leave the mlir Conda environment intact.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PROJECT_ROOT="$PWD"
source scripts/utils/environment.sh
EXPERIMENT="$PROJECT_ROOT/experiments/02_matmul_study"
PREFIX="$EXPERIMENT/deps/blis"
SOURCE="$EXPERIMENT/deps/blis-2.1"
mkdir -p "$EXPERIMENT/deps"
if [[ ! -d "$SOURCE" ]]; then
    git clone --depth 1 --branch 2.1 https://github.com/flame/blis.git "$SOURCE"
fi
[[ "$(git -C "$SOURCE" rev-parse HEAD)" == caf0db6be1202d9c83c79b51e75eceb96aa8b556 ]] || {
    echo 'Unexpected BLIS revision' >&2; exit 1;
}
if [[ ! -f "$PREFIX/lib/libblis.so" ]]; then
    (
        cd "$SOURCE"
        # Upstream 2.1 supplies Zen 3 kernels, also usable on Bergamo/Zen 4c.
        ./configure --prefix="$PREFIX" --enable-shared --disable-static \
            --enable-cblas --enable-threading=pthreads \
            CC="$CONDA_ENV/bin/x86_64-conda-linux-gnu-gcc" zen3
        make -j "${SLURM_CPUS_PER_TASK:-1}"
        make install
    )
    cp "$SOURCE/config.mk" "$PREFIX/config.mk"
    git -C "$SOURCE" rev-parse HEAD > "$PREFIX/source_commit.txt"
fi
"$CONDA_ENV/bin/x86_64-conda-linux-gnu-gcc" -O2 -fPIC -shared \
    "$EXPERIMENT/blis_metadata.c" -I "$PREFIX/include/blis" \
    -L "$PREFIX/lib" -Wl,-rpath,"$PREFIX/lib" -lblis -ldl \
    -o "$PREFIX/lib/blis_metadata.so"
[[ -f "$CONDA_ENV/lib/libopenblas.so.0" ]] || {
    echo 'OpenBLAS missing: install libopenblas in the mlir environment (see README).' >&2; exit 1;
}
