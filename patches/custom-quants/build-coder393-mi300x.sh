#!/usr/bin/env bash
# Reproduce glimmer-1.5-coder393-iq4r-s-v4-calib-i8head.rad (16.66 GiB) on 1x AMD MI300X (gfx942).
#
# Prerequisites:
#   - Ubuntu 24.04 + ROCm 7.x on an AMD MI300X (or multi-GPU ROCm host)
#   - Radiance v2.13.0 source tree (set RAD_SRC=/path/to/radiance-2.13.0-src)
#   - ~260 GiB free NVMe space under WORK (default: /work/rad-lab)
#
# Measured wall time on 1x MI300X (13 vCPU): ~2.2 hours (~$6.50-$8.00 at $2.99/hr).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-/work/rad-lab}"
RAD_SRC="${RAD_SRC:?Set RAD_SRC to your Radiance v2.13.0 source directory}"
RAD_BLD="${RAD_BLD:-${WORK}/radiance-build}"
OUT_RAD="${OUT_RAD:-${WORK}/out/glimmer-1.5-coder393-iq4r-s-v4-calib-i8head.rad}"

export PATH="/opt/rocm/bin:/opt/rocm/llvm/bin:${PATH}"

echo "=== 1. Install build tools and OpenBLAS (mandatory: ~35x faster GPTQ Cholesky) ==="
sudo apt-get update -qq
sudo apt-get install -y -qq cmake ninja-build aria2 curl jq libopenblas-dev python3-venv

echo "=== 2. Apply rad-convert-speedups.patch (adds RAD_LARGE_WORKERS=3 CPU+GPU overlap) ==="
if ! grep -q "RAD_LARGE_WORKERS" "${RAD_SRC}/tools/rad_convert.cpp"; then
    patch -d "${RAD_SRC}" -p1 < "${SCRIPT_DIR}/rad-convert-speedups.patch"
fi

echo "=== 3. Build rad-convert + libquant + museglimmer for MI300X (gfx942) ==="
CXX_BIN="$(command -v /opt/rocm/llvm/bin/clang++ || command -v clang++ || command -v hipcc)"
CC=cc CXX="${CXX_BIN}" cmake -S "${RAD_SRC}" -B "${RAD_BLD}" -GNinja \
    -DCMAKE_BUILD_TYPE=Release \
    -DRAD_WITH_HIP=ON \
    -DRAD_GPU_TARGETS="gfx942" \
    -DRAD_WITH_FFMPEG=OFF \
    -DRAD_BUILD_TESTS=OFF
grep -q "LQ_OPENBLAS:FILEPATH=.*libopenblas" "${RAD_BLD}/CMakeCache.txt" || {
    echo "ERROR: OpenBLAS was not detected by CMake; libquant will fall back to a slow scalar loop." >&2
    exit 1
}
ninja -C "${RAD_BLD}" rad-convert rad-info libquant libgeneric museglimmer

echo "=== 4. Download Coder393 BF16, official DFlash-2 assistant, and gostar77 7-projection Hessians ==="
mkdir -p "${WORK}/out"
python3 -m venv "${WORK}/venv"
# shellcheck disable=SC1091
source "${WORK}/venv/bin/activate"
pip install -q -U huggingface_hub hf_transfer

HF_HUB_ENABLE_HF_TRANSFER=1 hf download nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink \
    --include "BF16/*" --local-dir "${WORK}/coder393-raw"
BF16_DIR="${WORK}/coder393-raw/BF16"

HF_HUB_ENABLE_HF_TRANSFER=1 hf download meta-models/Muse-Glimmer-1.5-30B-assistant \
    --local-dir "${WORK}/glimmer-dflash2"

HF_HUB_ENABLE_HF_TRANSFER=1 hf download --repo-type dataset \
    gostar77/muse-glimmer-1.5-30b-iq6r-v4-calibration \
    --local-dir "${WORK}/gostar77-glimmer-grams"

curl -fsSL -o "${WORK}/muse15.jinja" \
    "https://huggingface.co/dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance/raw/main/muse15.jinja"

echo "=== 5. Convert with RAD_LARGE_WORKERS=3 + OPENBLAS_NUM_THREADS=4 (2.4x faster overlap) ==="
RADIANCE_HOME="${RAD_BLD}/radiance_home" \
CALIB="${WORK}/gostar77-glimmer-grams/grams" \
OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" \
RAD_LARGE_WORKERS="${RAD_LARGE_WORKERS:-3}" \
    "${RAD_BLD}/bin/rad-convert" "${BF16_DIR}" \
    --draft-model "${WORK}/glimmer-dflash2" \
    --tokenizer "${BF16_DIR}/tokenizer.json" \
    --chat-template "${WORK}/muse15.jinja" \
    --recipe "${SCRIPT_DIR}/glimmer-1.5-iq4r-s-v4-calib-i8head.recipe" \
    --set quantization_config.quant_method=compressed-tensors \
    --kv-cache-dtype i6r --max-seqs 3 --max-ctx 524288 \
    --gpus 0 --no-error \
    -o "${OUT_RAD}"

ls -lh "${OUT_RAD}"
sha256sum "${OUT_RAD}"
