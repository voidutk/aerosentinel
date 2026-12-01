#!/usr/bin/env bash
# Train and evaluate one N-CMAPSS experiment on a Kaggle GPU notebook (SPEC §12).
#
# Usage (in a Kaggle notebook cell, GPU on, internet on):
#   !bash <(curl -fsSL https://raw.githubusercontent.com/voidutk/aerosentinel/<sha>/scripts/kaggle_train.sh) \
#       <experiment> <dir containing N-CMAPSS_DS02-006.h5> <sha>
#
#   <experiment>  e.g. ncmapss-ds02_tcn_single-full-res-cap48-ds1 (the ds1 configs of the
#                 frozen Kaggle picks, see reports/results/ncmapss-ds02_data_model-ranking-*.json)
#   <h5 dir>      a Kaggle input dataset holding the DS02 file, e.g. /kaggle/input/ncmapss-ds02
#   <sha>         the commit to run (default: main). Use the commit that holds the ds1 configs.
#
# What it does:
#   1. Clones the public repo at <sha> into /kaggle/working/aerosentinel.
#   2. Installs the package with --no-deps, so Kaggle's preinstalled CUDA torch is kept (never
#      the CPU wheel), and installs only missing runtime deps (hydra-core, h5py, lightgbm).
#   3. Builds the DS02 per-unit store from <h5 dir>; prepare_ncmapss.py --raw-dir checks the
#      file's SHA256 against configs/data_checksums.txt and never writes data/raw/.
#   4. Trains seeds 0, 1, 2 (each from the clean clone, so train_commit = <sha>), then runs
#      the test evaluation, which writes reports/results/<experiment>.json.
#   5. Packs the results JSON, run metadata, fold checkpoints and OOF predictions into
#      /kaggle/working/<experiment>.tar.gz. Download it and unpack it at the repo root.
set -euo pipefail

EXP=${1:?usage: kaggle_train.sh <experiment> <h5 dir> [sha]}
H5DIR=${2:?usage: kaggle_train.sh <experiment> <h5 dir> [sha]}
SHA=${3:-main}
REPO=https://github.com/voidutk/aerosentinel.git
WORK=${KAGGLE_WORKING:-/kaggle/working}
SRC="$WORK/aerosentinel"

if [ ! -d "$SRC/.git" ]; then
  git clone --quiet "$REPO" "$SRC"
fi
cd "$SRC"
git fetch --quiet origin
git checkout --quiet "$SHA"
echo "[kaggle] commit $(git rev-parse HEAD)"

python - <<'PY'
import torch
print(f"[kaggle] torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("no GPU: enable a GPU accelerator in the notebook settings")
PY

pip install --quiet --no-deps -e .
for mod in hydra:hydra-core h5py:h5py lightgbm:lightgbm omegaconf:omegaconf; do
  python -c "import ${mod%%:*}" 2>/dev/null || pip install --quiet "${mod##*:}"
done

test -f "configs/experiment/$EXP.yaml" || { echo "no config $EXP at $SHA"; exit 2; }
python scripts/prepare_ncmapss.py --datasets DS02 --raw-dir "$H5DIR"
git status --porcelain -- src configs pyproject.toml uv.lock | grep . && {
  echo "[kaggle] tree is dirty after setup; refusing to train"; exit 3; } || true

for seed in 0 1 2; do
  python -m aerosentinel.train "experiment=$EXP" "seed=$seed"
done
python -m aerosentinel.evaluate "experiment=$EXP"

tar czf "$WORK/$EXP.tar.gz" "reports/results/$EXP.json" "outputs/runs/$EXP"
echo "[kaggle] wrote $WORK/$EXP.tar.gz ($(du -h "$WORK/$EXP.tar.gz" | cut -f1))"
