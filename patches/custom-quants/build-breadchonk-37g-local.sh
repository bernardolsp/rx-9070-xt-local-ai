#!/usr/bin/env bash
# Reproduce breadchonk-v3-37g-downboost-mtp.rad (37.04 GiB, 0 MiB swap on 32 GB RAM) locally on CPU for $0.
#
# How it works (no GPU rental required):
#   Stage 1 (~3 min CPU): Bake Breadchonk v3.0's 88 modified dense INT8 tensors (Shards 1 & 4 only,
#                         21.7 GiB download) into danielcherubini's EXPCALIB IQ2R-XL .rad via --reuse --changed.
#   Stage 2 (~37 s CPU):  Combine EXPCALIB u2/u3/u4 gate_up + Breadchonk dense trunk from Stage 1 with
#                         EXPCALIB u3/u4 ffn_down_exps (16/28 layers) from danielcherubini's IQ3R-S .rad
#                         via --reuse A --reuse B --reuse-only (needs rad-convert-speedups.patch).
#
# Prerequisites:
#   - Radiance v2.13.0 built with rad-convert-speedups.patch (set RAD_BLD=/path/to/radiance-build)
#   - ~140 GiB temporary disk space during assembly (~37 GiB final output)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAD_BLD="${RAD_BLD:?Set RAD_BLD to your Radiance v2.13.0 build directory (patched with rad-convert-speedups.patch)}"
WORK="${WORK:-${PWD}/_breadchonk_37g_work}"
OUT_RAD="${OUT_RAD:-${PWD}/breadchonk-v3-37g-downboost-mtp.rad}"

export RADIANCE_HOME="${RAD_BLD}/radiance_home"
export EXPCALIB="/models/mistral-5-nano/expcalib"

mkdir -p "${WORK}/src" "${WORK}/meta"

echo "=== 1. Download danielcherubini EXPCALIB reference .rad containers + recipes ==="
aria2c -x 8 -s 8 -k 8M -c -d "${WORK}" -o nemochonk-nano-iq2r-xl-mtp.rad \
    "https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance/resolve/main/nemochonk-nano-iq2r-xl-mtp.rad"
aria2c -x 8 -s 8 -k 8M -c -d "${WORK}" -o nemochonk-nano-iq3r-s-mtp.rad \
    "https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance/resolve/main/nemochonk-nano-iq3r-s-mtp.rad"
curl -fsSL -o "${WORK}/iq2r-xl-mtp.recipe" \
    "https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance/raw/main/recipes/nemochonk-nano-iq2r-xl-mtp.recipe"
curl -fsSL -o "${WORK}/mistrallarge5.jinja" \
    "https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance/raw/main/recipes/mistrallarge5.jinja"

echo "=== 2. Download ONLY Shards 1 & 4 of chleba/breadchonk-nano-95b (skips 37.2 GiB of unchanged experts) ==="
for f in params.json tekken.json tokenizer.json consolidated.safetensors.index.json; do
    curl -fsSL -o "${WORK}/src/${f}" "https://huggingface.co/chleba/breadchonk-nano-95b/resolve/main/${f}" 2>/dev/null || true
    cp -f "${WORK}/src/${f}" "${WORK}/meta/${f}" 2>/dev/null || true
done
aria2c -x 8 -s 8 -k 8M -c -d "${WORK}/src" -o consolidated-00001-of-00004.safetensors \
    "https://huggingface.co/chleba/breadchonk-nano-95b/resolve/main/consolidated-00001-of-00004.safetensors"
aria2c -x 8 -s 8 -k 8M -c -d "${WORK}/src" -o consolidated-00004-of-00004.safetensors \
    "https://huggingface.co/chleba/breadchonk-nano-95b/resolve/main/consolidated-00004-of-00004.safetensors"

python3 - "${WORK}/src/consolidated.safetensors.index.json" "${WORK}/changed.txt" <<'PY'
import json, sys
idx = json.load(open(sys.argv[1]))["weight_map"]
changed = sorted([
    k for k in idx
    if k.endswith(".weight") and any(s in k for s in [
        ".attention.wq.weight", ".attention.wk.weight", ".attention.wv.weight", ".attention.wo.weight",
        ".shared_experts.w1.weight", ".shared_experts.w2.weight",
    ])
])
open(sys.argv[2], "w").write("\n".join(changed) + "\n")
print(f"Marked {len(changed)} Breadchonk v3.0 dense tensors as changed")
PY

echo "=== 3. Stage 1 (~3 min CPU): Bake Breadchonk v3.0 dense INT8 weights into IQ2R-XL ==="
ROCR_VISIBLE_DEVICES="" "${RAD_BLD}/bin/rad-convert" "${WORK}/src" \
    --reuse "${WORK}/nemochonk-nano-iq2r-xl-mtp.rad" \
    --changed "${WORK}/changed.txt" \
    --tokenizer "${WORK}/src/tokenizer.json" \
    --chat-template "${WORK}/mistrallarge5.jinja" \
    --recipe "${WORK}/iq2r-xl-mtp.recipe" \
    --set quantization_config.quant_method=w8a8 \
    --set quantization_config.fmt=fwht128 \
    --max-seqs 1 --max-ctx 327680 \
    --cpu --no-error \
    -o "${WORK}/breadchonk-iq2r-xl-mtp.rad"

echo "=== 4. Stage 2 (~37 s CPU): Assemble 37.04 GiB down-boosted container via --reuse-only ==="
ROCR_VISIBLE_DEVICES="" "${RAD_BLD}/bin/rad-convert" "${WORK}/meta" \
    --reuse "${WORK}/breadchonk-iq2r-xl-mtp.rad" \
    --reuse "${WORK}/nemochonk-nano-iq3r-s-mtp.rad" \
    --reuse-only \
    --tokenizer "${WORK}/meta/tokenizer.json" \
    --chat-template "${WORK}/mistrallarge5.jinja" \
    --recipe "${SCRIPT_DIR}/breadchonk-v3-37g-downboost-mtp.recipe" \
    --set quantization_config.quant_method=w8a8 \
    --set quantization_config.fmt=fwht128 \
    --max-seqs 1 --max-ctx 327680 \
    --cpu --no-error \
    -o "${OUT_RAD}"

ls -lh "${OUT_RAD}"
echo "Done. You can now remove temporary directory: ${WORK}"
