#!/usr/bin/env bash
# One-shot setup + train + evaluate for the keypoint model (scripts/train.py) on a Linux GPU machine.
#
# Target environment: Python 3.11 with PyTorch 2.3.0 already installed (CUDA 11.x).
# The script reuses that system PyTorch (a venv with --system-site-packages) and only
# installs the small extra dependencies, so it never replaces the CUDA build of torch.
#
# Usage:
#   curl -LO https://raw.githubusercontent.com/thisiselijah/dl-project/master/scripts/run_remote.sh
#   bash run_remote.sh
#
#   # or from inside an existing clone
#   DATA_ZIP=/path/to/mtddh_xray_2d_course_60_20_20.zip bash scripts/run_remote.sh
#
# Settings (environment variables, all optional):
#   REPO_URL        git repo to clone            (default: github.com/thisiselijah/dl-project)
#   BRANCH          branch to check out          (default: master)
#   WORKDIR         where to clone; keep it on local disk, not on a network/FUSE mount
#                   such as PrimeHub /phfs (git and the dataloader break or crawl there)
#                   (default: $HOME/dl-project)
#   SAVE_DIR        persistent folder the run outputs (best.pt, last.pt, logs) are copied
#                   to, also on failure. Default: <PrimeHub group volume>/runs, i.e. the
#                   first writable folder under /project; otherwise ./artifacts in the
#                   directory the script was started from. On PrimeHub avoid /phfs (large
#                   files fail with I/O errors) and ./artifacts (job artifacts cap: 100 MB).
#   PYTHON          python that has torch 2.3.0  (default: python3)
#   DATA_GDRIVE_FOLDER  Google Drive folder holding the dataset zip (default: the course
#                   dataset folder below; used when no other data source is given)
#   DATA_ZIP        local path to the dataset zip
#   DATA_GDRIVE_ID  Google Drive file id of the zip (file must be shared "anyone with the link")
#   DATA_URL        direct download URL of the zip
#   NAME            run name                     (default: fused_1024)
#   GPUS            number of GPUs               (default: 2)
#   EPOCHS          (default: 100)
#   BATCH           global batch size            (default: 8)
#   WORKERS         dataloader workers per GPU   (default: 4)
#   PRETRAINED      1 = ImageNet backbone weights, 0 = random init (default: 1)
#   TRAIN_ARGS      extra arguments for scripts/train.py, e.g. "--lr 3e-4 --sigma 3"
#   SKIP_TRAIN      1 = only evaluate an existing best.pt
#   GDRIVE_TOKEN    rclone OAuth token JSON (from `rclone authorize "drive"` on your own
#                   machine). When set, the outputs are also uploaded to Google Drive.
#                   Treat it like a password: it grants access to your whole Drive.
#   GDRIVE_FOLDER_ID  Drive folder to upload into; files go to <folder>/fused/<NAME>/
#                   (default: the course runs folder 1B-r42FhPt0dAEoruK0fBNrUS6-Bebvhd)
#   UPLOAD_LAST     1 = also upload last.pt (~330 MB, for resuming elsewhere) (default: 0)
#   VENV            virtualenv to create or reuse (default: ./.venv-train)
#   STAGE1          name of a finished stage-1 run: train the stage-2 patch refiner
#                   (scripts/train_refine.py) for it instead, and evaluate both stages.
#                   Its best.pt is read from $SAVE_DIR/$STAGE1/, else downloaded from
#                   Google Drive fused/$STAGE1/ (needs GDRIVE_TOKEN). TRAIN_ARGS then go
#                   to train_refine.py, e.g. "--jitter 6"
#   STAGE1_WEIGHTS  explicit path to the stage-1 best.pt (overrides the lookup above)
#   EVAL_ARGS       extra arguments for scripts/evaluate.py, e.g. "--refine-flip"
set -euo pipefail

START_DIR="$(pwd)"

REPO_URL="${REPO_URL:-https://github.com/thisiselijah/dl-project.git}"
BRANCH="${BRANCH:-master}"
WORKDIR="${WORKDIR:-$HOME/dl-project}"
if [ -z "${SAVE_DIR:-}" ]; then
    SAVE_DIR="$START_DIR/artifacts"
    for g in /project/*/; do  # PrimeHub group volume (persistent, handles large files)
        if [ -d "$g" ] && [ -w "$g" ]; then SAVE_DIR="${g%/}/runs"; break; fi
    done
fi
PYTHON="${PYTHON:-python3}"
NAME="${NAME:-fused_1024}"
GPUS="${GPUS:-2}"
EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-8}"
WORKERS="${WORKERS:-4}"
PRETRAINED="${PRETRAINED:-1}"
TRAIN_ARGS="${TRAIN_ARGS:-}"
STAGE1="${STAGE1:-}"
STAGE1_WEIGHTS="${STAGE1_WEIGHTS:-}"
EVAL_ARGS="${EVAL_ARGS:-}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
GDRIVE_FOLDER_ID="${GDRIVE_FOLDER_ID:-1B-r42FhPt0dAEoruK0fBNrUS6-Bebvhd}"
UPLOAD_LAST="${UPLOAD_LAST:-0}"
DATA_GDRIVE_FOLDER="${DATA_GDRIVE_FOLDER:-https://drive.google.com/drive/folders/1wzbiCS0dDGKhELRepNBNP5hFW2gwzm1I}"

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
die() { printf '\033[1;31merror: %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
step "1/8 install uv"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
uv --version

# ---------------------------------------------------------------------------
step "2/8 get the code"
if [ -f scripts/train.py ] && [ -d src/dl_project ]; then
    echo "already inside the repo: $(pwd)"
else
    if [ -d "$WORKDIR/.git" ]; then
        git -C "$WORKDIR" fetch origin "$BRANCH"
        git -C "$WORKDIR" checkout "$BRANCH"
        git -C "$WORKDIR" pull --ff-only origin "$BRANCH"
    else
        git clone --branch "$BRANCH" "$REPO_URL" "$WORKDIR"
    fi
    cd "$WORKDIR"
fi
ROOT="$(pwd)"

# ---------------------------------------------------------------------------
step "3/8 python environment (reuse the system PyTorch)"
command -v "$PYTHON" >/dev/null 2>&1 || die "$PYTHON not found; set PYTHON=/path/to/python3.11"
"$PYTHON" -c "import sys; print('system python', sys.version.split()[0])"

VENV="${VENV:-$ROOT/.venv-train}"
if [ ! -x "$VENV/bin/python" ]; then
    uv venv --python "$(command -v "$PYTHON")" --system-site-packages "$VENV"
fi
PY="$VENV/bin/python"

if ! "$PY" -c "import torch" >/dev/null 2>&1; then
    # no system torch: install 2.3.0 (cu118 build; runs on CUDA 11.x drivers >= 450.80)
    echo "torch not found, installing torch 2.3.0 + torchvision 0.18.0 (cu118)"
    uv pip install --python "$PY" "torch==2.3.0" "torchvision==0.18.0" \
        --index-url https://download.pytorch.org/whl/cu118
fi
if ! "$PY" -c "import torchvision" >/dev/null 2>&1; then
    TORCH_VER="$("$PY" -c 'import torch; print(torch.__version__.split("+")[0])')"
    [ "$TORCH_VER" = "2.3.0" ] || die "torchvision missing; install the version matching torch $TORCH_VER"
    uv pip install --python "$PY" --no-deps "torchvision==0.18.0" \
        --index-url https://download.pytorch.org/whl/cu118
fi

# numpy<2: PyTorch 2.3 is built against NumPy 1.x
uv pip install --python "$PY" "numpy<2" pillow scipy matplotlib tqdm gdown \
    cython json_tricks munkres xtcocotools \
    "mmengine>=0.4.0,<1.0.0" "mmcv-lite>=2.0.0,<3.0.0"
uv pip install --python "$PY" --no-deps "mmpose==1.3.2"

"$PY" - <<'EOF'
import sys, numpy, torch, torchvision
from mmpose.evaluation.functional import keypoint_nme  # noqa: F401
print(f"python {sys.version.split()[0]}  torch {torch.__version__}  "
      f"torchvision {torchvision.__version__}  numpy {numpy.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}  "
      f"GPUs: {torch.cuda.device_count()}  CUDA runtime: {torch.version.cuda}")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i} {p.name} {p.total_memory / 2**30:.1f} GB")
EOF

# ---------------------------------------------------------------------------
step "4/8 dataset"
if [ -d data/train/images ] && [ -d data/val/images ] && [ -d data/test/images ]; then
    echo "data/ already present, skipping download"
else
    mkdir -p data
    ZIP="data/mtddh.zip"
    if [ -n "${DATA_ZIP:-}" ]; then
        [ -f "$DATA_ZIP" ] || die "DATA_ZIP=$DATA_ZIP not found"
        ZIP="$DATA_ZIP"
    elif [ -n "${DATA_GDRIVE_ID:-}" ]; then
        "$PY" -m gdown "$DATA_GDRIVE_ID" -O "$ZIP"
    elif [ -n "${DATA_URL:-}" ]; then
        curl -L --fail -o "$ZIP" "$DATA_URL"
    else
        echo "downloading the dataset folder: $DATA_GDRIVE_FOLDER"
        rm -rf data/_gdrive
        "$PY" -m gdown --folder "$DATA_GDRIVE_FOLDER" -O data/_gdrive
        FOUND="$(find data/_gdrive -name '*.zip' | head -n 1)"
        [ -n "$FOUND" ] || die "no .zip found in $DATA_GDRIVE_FOLDER"
        mv "$FOUND" "$ZIP"
        rm -rf data/_gdrive
    fi
    if command -v unzip >/dev/null 2>&1; then
        unzip -q -o "$ZIP" -d data
    else
        "$PY" -m zipfile -e "$ZIP" data
    fi
    [ "$ZIP" = "data/mtddh.zip" ] && rm -f "$ZIP"
fi
for s in train val test; do
    printf '  %-5s %s images\n' "$s" "$(find "data/$s/images" -type f | wc -l)"
done

# ---------------------------------------------------------------------------
step "5/8 pretrained weights"
if [ "$PRETRAINED" = "1" ]; then
    "$PY" -c "from torchvision.models import resnet50, ResNet50_Weights; \
resnet50(weights=ResNet50_Weights.IMAGENET1K_V2); print('ResNet50 ImageNet weights cached')"
    # stage-1 backbone (convnext_t unless TRAIN_ARGS picks another): download it once here,
    # not from both DDP ranks
    CNX=$(printf '%s' "$TRAIN_ARGS" | grep -oE 'convnext_[tsb]' | head -1 || true)
    case "$TRAIN_ARGS" in *--backbone*|*restrans*|*"--model unet"*) ;; *) CNX="${CNX:-convnext_t}" ;; esac
    if [ -n "$CNX" ]; then
        PYTHONPATH=src "$PY" -c "from dl_project.models.convnext import ConvNeXtBackbone; \
ConvNeXtBackbone('$CNX', pretrained=True); print('$CNX ImageNet weights cached')"
    fi
    PRETRAIN_FLAG="--pretrained"
else
    echo "PRETRAINED=0: training from random init"
    PRETRAIN_FLAG="--no-pretrained"
fi

# ---------------------------------------------------------------------------
RUN_DIR="runs/fused/$NAME"
SAVE_RUN="$SAVE_DIR/$NAME"
export PYTHONUNBUFFERED=1
# small result files kept and uploaded alongside the weights
RESULT_FILES=(results.csv results.png train.log test_metrics.txt test_preds.csv
    test_pred_grid.jpg test_pred_worst.jpg)

save_outputs() {
    # copy whatever exists so far (runs on success and on failure)
    [ -d "$ROOT/$RUN_DIR" ] || return 0
    mkdir -p "$SAVE_RUN"
    for f in best.pt last.pt "${RESULT_FILES[@]}"; do
        [ -f "$ROOT/$RUN_DIR/$f" ] && cp -f "$ROOT/$RUN_DIR/$f" "$SAVE_RUN/" || true
    done
    echo "outputs copied to $SAVE_RUN"
    upload_gdrive || echo "warning: Google Drive upload failed (outputs are still in $SAVE_RUN)"
}

install_rclone() {
    command -v rclone >/dev/null 2>&1 && return 0
    local arch tmp
    case "$(uname -m)" in
        x86_64) arch=amd64 ;;
        aarch64 | arm64) arch=arm64 ;;
        *) echo "unsupported arch $(uname -m)"; return 1 ;;
    esac
    tmp="$(mktemp -d)"
    curl -LsSf -o "$tmp/rclone.zip" "https://downloads.rclone.org/rclone-current-linux-$arch.zip"
    "$PY" -m zipfile -e "$tmp/rclone.zip" "$tmp"
    mkdir -p "$HOME/.local/bin"
    install -m 755 "$tmp"/rclone-*/rclone "$HOME/.local/bin/rclone"
    rm -rf "$tmp"
    export PATH="$HOME/.local/bin:$PATH"
}

upload_gdrive() {
    [ -n "${GDRIVE_TOKEN:-}" ] || return 0
    echo "uploading to Google Drive folder $GDRIVE_FOLDER_ID: fused/$NAME/"
    install_rclone
    local files=(best.pt "${RESULT_FILES[@]}")
    [ "$UPLOAD_LAST" = "1" ] && files+=(last.pt)
    local filters=()
    for f in "${files[@]}"; do filters+=(--include "/$f"); done
    # remote "gdrive" configured only through environment variables (nothing written to disk)
    RCLONE_CONFIG_GDRIVE_TYPE=drive \
    RCLONE_CONFIG_GDRIVE_SCOPE=drive \
    RCLONE_CONFIG_GDRIVE_TOKEN="$GDRIVE_TOKEN" \
    RCLONE_CONFIG_GDRIVE_ROOT_FOLDER_ID="$GDRIVE_FOLDER_ID" \
        rclone copy "$ROOT/$RUN_DIR" "gdrive:fused/$NAME" "${filters[@]}" \
        --stats 30s --stats-one-line
    echo "uploaded to Google Drive: fused/$NAME/"
}
trap save_outputs EXIT

# a previous job saved last.pt but the local copy is gone: restore it to resume
if [ ! -f "$RUN_DIR/last.pt" ] && [ -f "$SAVE_RUN/last.pt" ]; then
    echo "restoring $SAVE_RUN/last.pt to resume"
    mkdir -p "$RUN_DIR"
    cp -f "$SAVE_RUN/last.pt" "$SAVE_RUN/results.csv" "$RUN_DIR/" 2>/dev/null || true
    [ -f "$SAVE_RUN/best.pt" ] && cp -f "$SAVE_RUN/best.pt" "$RUN_DIR/"
fi

fetch_stage1() {
    # -> STAGE1_WEIGHTS: local copy of the stage-1 best.pt
    [ -n "$STAGE1_WEIGHTS" ] && { [ -f "$STAGE1_WEIGHTS" ] || die "STAGE1_WEIGHTS=$STAGE1_WEIGHTS not found"; return 0; }
    STAGE1_WEIGHTS="$SAVE_DIR/$STAGE1/best.pt"
    [ -f "$STAGE1_WEIGHTS" ] && return 0
    [ -n "${GDRIVE_TOKEN:-}" ] || die "$STAGE1_WEIGHTS not found (set STAGE1_WEIGHTS or GDRIVE_TOKEN)"
    install_rclone
    STAGE1_WEIGHTS="$ROOT/runs/fused/$STAGE1/best.pt"
    echo "downloading fused/$STAGE1/best.pt from Google Drive"
    RCLONE_CONFIG_GDRIVE_TYPE=drive \
    RCLONE_CONFIG_GDRIVE_SCOPE=drive \
    RCLONE_CONFIG_GDRIVE_TOKEN="$GDRIVE_TOKEN" \
    RCLONE_CONFIG_GDRIVE_ROOT_FOLDER_ID="$GDRIVE_FOLDER_ID" \
        rclone copyto "gdrive:fused/$STAGE1/best.pt" "$STAGE1_WEIGHTS"
    [ -f "$STAGE1_WEIGHTS" ] || die "could not get the stage-1 weights for $STAGE1"
}

step "6/8 train ($RUN_DIR)"
if [ -n "$STAGE1" ]; then
    fetch_stage1
    echo "stage 1: $STAGE1_WEIGHTS"
fi
if [ "$SKIP_TRAIN" = "1" ]; then
    echo "SKIP_TRAIN=1"
elif [ -n "$STAGE1" ]; then
    # stage-2 refiner: single GPU, short epochs, no resume (restarts from scratch)
    mkdir -p "$RUN_DIR"
    # shellcheck disable=SC2086
    "$PY" scripts/train_refine.py --stage1 "$STAGE1_WEIGHTS" --name "$NAME" \
        --epochs "$EPOCHS" --batch "$BATCH" --workers "$WORKERS" $PRETRAIN_FLAG $TRAIN_ARGS \
        2>&1 | tee "$RUN_DIR/train.log"
elif [ -f "$RUN_DIR/last.pt" ]; then
    echo "found $RUN_DIR/last.pt, resuming"
    "$PY" scripts/train.py --resume "$RUN_DIR/last.pt" --gpus "$GPUS" --workers "$WORKERS" \
        2>&1 | tee -a "$RUN_DIR/train.log"
else
    mkdir -p "$RUN_DIR"
    # shellcheck disable=SC2086
    "$PY" scripts/train.py --name "$NAME" --gpus "$GPUS" --epochs "$EPOCHS" \
        --batch "$BATCH" --workers "$WORKERS" $PRETRAIN_FLAG $TRAIN_ARGS \
        2>&1 | tee "$RUN_DIR/train.log"
fi

# ---------------------------------------------------------------------------
step "7/8 evaluate on test"
[ -f "$RUN_DIR/best.pt" ] || die "$RUN_DIR/best.pt not found"
if [ -n "$STAGE1" ]; then
    EVAL_WEIGHTS=(--weights "$STAGE1_WEIGHTS" --refiner "$RUN_DIR/best.pt")
else
    EVAL_WEIGHTS=(--weights "$RUN_DIR/best.pt")
fi
# shellcheck disable=SC2086
"$PY" scripts/evaluate.py "${EVAL_WEIGHTS[@]}" --split test \
    --workers "$WORKERS" --save-csv "$RUN_DIR/test_preds.csv" $EVAL_ARGS \
    2>&1 | tee "$RUN_DIR/test_metrics.txt"

# plots are nice to have: a failure here must not lose the run
"$PY" scripts/plot_results.py "$RUN_DIR/results.csv" \
    || echo "warning: plot_results.py failed"
"$PY" scripts/plot_preds.py "$RUN_DIR/test_preds.csv" --data-dir data --split test \
    || echo "warning: plot_preds.py failed"

step "8/8 save outputs"
save_outputs
trap - EXIT
echo "weights : $SAVE_RUN/best.pt"
echo "log     : $SAVE_RUN/results.csv"
echo "metrics : $SAVE_RUN/test_metrics.txt"
echo "plots   : $SAVE_RUN/results.png, test_pred_grid.jpg, test_pred_worst.jpg"
