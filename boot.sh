#!/usr/bin/env sh
set -eu

REPO_URL="${REPO_URL:-https://github.com/ducmanh-jr/AI_styles.git}"
BRANCH="${BRANCH:-main}"
TARGET_DIR="${TARGET_DIR:-/kaggle/working/AI_styles}"
MODE="${1:-distill}"
TARGET_SAMPLES="${TARGET_SAMPLES:-1500}"
WORKERS="${WORKERS:-8}"
OUT_DIR="${OUT_DIR:-/kaggle/working/aethelgard_stylist_v1}"
SERVE_LOG="${SERVE_LOG:-clean}"
BOOT_LOG="/tmp/aethelgard_boot.log"
START_TS="$(date +%s)"

CLEAN_SERVE=0
if [ "$MODE" = "serve" ] && [ "$SERVE_LOG" != "debug" ]; then
    CLEAN_SERVE=1
    : > "$BOOT_LOG"
fi

boot_error_report() {
    step_name="$1"
    exit_code="$2"
    err_msg="$3"
    printf '\n[%s] THẤT BẠI (mã lỗi %s)\n\n' "$step_name" "$exit_code"
    echo "=== AETHELGARD ERROR REPORT ==="
    echo "time:       $(date -Iseconds 2>/dev/null || date)"
    echo "repo:       $REPO_URL ($BRANCH)"
    echo "step:       $step_name"
    echo "exit_code:  $exit_code"
    echo "error:      $err_msg"
    if command -v nvidia-smi >/dev/null 2>&1; then
        echo "gpu:        $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null | tr '\n' ';' || echo 'unavailable')"
    else
        echo "gpu:        nvidia-smi not found"
    fi
    if [ -f "$BOOT_LOG" ]; then
        echo "--- LOG ($BOOT_LOG) ---"
        tail -n 120 "$BOOT_LOG" 2>/dev/null || true
    fi
    echo "=== END ERROR REPORT ==="
    exit "$exit_code"
}

run_quiet() {
    step_name="$1"
    shift
    if "$@" >>"$BOOT_LOG" 2>&1; then
        :
    else
        rc=$?
        boot_error_report "$step_name" "$rc" "Lệnh thất bại: $*"
    fi
}

if [ "$CLEAN_SERVE" -eq 0 ]; then
    echo "=== [Aethelgard AI_styles Boot] repo=$REPO_URL branch=$BRANCH mode=$MODE ==="
fi

if [ ! -d "$TARGET_DIR/.git" ]; then
    rm -rf "$TARGET_DIR"
    if [ "$CLEAN_SERVE" -eq 1 ]; then
        run_quiet "1/5" git clone -q --depth 1 --single-branch --branch "$BRANCH" "$REPO_URL" "$TARGET_DIR"
    else
        git clone -q --depth 1 --single-branch --branch "$BRANCH" "$REPO_URL" "$TARGET_DIR"
    fi
else
    if [ "$CLEAN_SERVE" -eq 1 ]; then
        run_quiet "1/5" git -C "$TARGET_DIR" remote set-url origin "$REPO_URL"
        run_quiet "1/5" git -C "$TARGET_DIR" fetch -q --depth 1 origin "$BRANCH"
        run_quiet "1/5" git -C "$TARGET_DIR" checkout -q -B "$BRANCH" "origin/$BRANCH"
        run_quiet "1/5" git -C "$TARGET_DIR" reset --hard -q "origin/$BRANCH"
    else
        git -C "$TARGET_DIR" remote set-url origin "$REPO_URL"
        git -C "$TARGET_DIR" fetch -q --depth 1 origin "$BRANCH"
        git -C "$TARGET_DIR" checkout -B "$BRANCH" "origin/$BRANCH"
        git -C "$TARGET_DIR" reset --hard -q "origin/$BRANCH"
    fi
fi

cd "$TARGET_DIR"
export FASHION_MALL_DB_PATH="$TARGET_DIR/data/fashion_mall.db"

DEPS_STATUS="đã có sẵn"
if [ ! -f "/tmp/.ai_styles_deps_ok" ]; then
    DEPS_STATUS="đã cài mới"
    if [ "$CLEAN_SERVE" -eq 1 ]; then
        run_quiet "1/5" pip install -q --upgrade pip
        run_quiet "1/5" pip install -q -r "$TARGET_DIR/requirements.txt"
        if ! command -v cloudflared >/dev/null 2>&1; then
            run_quiet "1/5" curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared
            run_quiet "1/5" chmod +x /usr/local/bin/cloudflared
        fi
    else
        echo ">>> Installing dependencies..."
        pip install -q --upgrade pip
        pip install -q -r "$TARGET_DIR/requirements.txt"
        if ! command -v cloudflared >/dev/null 2>&1; then
            curl -sL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared
            chmod +x /usr/local/bin/cloudflared
        fi
    fi
    touch /tmp/.ai_styles_deps_ok
fi

if [ "$CLEAN_SERVE" -eq 1 ]; then
    if [ "${SKIP_GPU_CHECK:-0}" != "1" ]; then
        if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
            boot_error_report "1/5" 1 "Không phát hiện GPU CUDA. Vào Kaggle Settings -> Accelerator -> chọn GPU T4 x2 rồi chạy lại."
        fi
    fi

    BOOT_ELAPSED=$(( $(date +%s) - START_TS ))
    export SERVE_LOG
    export AI_STYLES_START_TS="$START_TS"
    export AI_STYLES_HEADER_SHOWN=1
    export AI_STYLES_DEPS_STATUS="$DEPS_STATUS"
    export AI_STYLES_BOOT_ELAPSED="$BOOT_ELAPSED"
    python -c '
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path("serving")))
from serve_ui import ServeUI, read_env_info, read_git_info, read_gpu_info
ui = ServeUI()
git_info = read_git_info(Path("."))
gpu_info = read_gpu_info()
commit = git_info["commit"]
gpu_summary = gpu_info["summary"]
ui.print_header(git_info, read_env_info(), gpu_info)
deps = os.getenv("AI_STYLES_DEPS_STATUS", "đã có sẵn")
sec = os.getenv("AI_STYLES_BOOT_ELAPSED", "0")
ui.stage_header(1, 5, "Đồng bộ mã nguồn & môi trường...", f"xong ({sec}s)")
ui.stage_sub(f"Mã nguồn:   đã cập nhật mới nhất ({commit})")
ui.stage_sub(f"Phụ thuộc:  {deps} · cloudflared sẵn sàng")
ui.stage_sub(f"GPU check:  {gpu_summary}", last=True)
ui.stage_bar(15)
'
fi

case "$MODE" in
    bge|index)
        python "$TARGET_DIR/data_engine/enrich_catalog.py"
        python "$TARGET_DIR/serving/kaggle_master_pipeline.py" build-bge
        python "$TARGET_DIR/eval/eval_hard_retrieval.py"
        ;;
    distill)
        python "$TARGET_DIR/data_engine/enrich_catalog.py"
        python "$TARGET_DIR/serving/kaggle_master_pipeline.py" build-bge
        python "$TARGET_DIR/serving/kaggle_master_pipeline.py" distill --target "$TARGET_SAMPLES" --workers "$WORKERS"
        ;;
    sft)
        set -- train --stage sft --out "$OUT_DIR"
        if [ -n "${SFT_FILE:-}" ]; then set -- "$@" --sft "$SFT_FILE"; fi
        if [ -n "${DPO_FILE:-}" ]; then set -- "$@" --dpo "$DPO_FILE"; fi
        if [ -n "${RESUME_ADAPTER:-}" ]; then set -- "$@" --resume "$RESUME_ADAPTER"; fi
        if [ -n "${SFT_EPOCHS:-}" ]; then set -- "$@" --sft-epochs "$SFT_EPOCHS"; fi
        if [ -n "${DPO_EPOCHS:-}" ]; then set -- "$@" --dpo-epochs "$DPO_EPOCHS"; fi
        python "$TARGET_DIR/serving/kaggle_master_pipeline.py" "$@"
        ;;
    dpo)
        set -- train --stage dpo --resume "${RESUME_ADAPTER:-$OUT_DIR/stage1_sft_lora}" --out "$OUT_DIR"
        if [ -n "${SFT_FILE:-}" ]; then set -- "$@" --sft "$SFT_FILE"; fi
        if [ -n "${DPO_FILE:-}" ]; then set -- "$@" --dpo "$DPO_FILE"; fi
        if [ -n "${DPO_EPOCHS:-}" ]; then set -- "$@" --dpo-epochs "$DPO_EPOCHS"; fi
        python "$TARGET_DIR/serving/kaggle_master_pipeline.py" "$@"
        ;;
    train)
        set -- train --stage both --out "$OUT_DIR"
        if [ -n "${SFT_FILE:-}" ]; then set -- "$@" --sft "$SFT_FILE"; fi
        if [ -n "${DPO_FILE:-}" ]; then set -- "$@" --dpo "$DPO_FILE"; fi
        if [ -n "${RESUME_ADAPTER:-}" ]; then set -- "$@" --resume "$RESUME_ADAPTER"; fi
        if [ -n "${SFT_EPOCHS:-}" ]; then set -- "$@" --sft-epochs "$SFT_EPOCHS"; fi
        if [ -n "${DPO_EPOCHS:-}" ]; then set -- "$@" --dpo-epochs "$DPO_EPOCHS"; fi
        python "$TARGET_DIR/serving/kaggle_master_pipeline.py" "$@"
        ;;
    backup)
        python "$TARGET_DIR/serving/kaggle_master_pipeline.py" backup --out "$OUT_DIR"
        ;;
    eval)
        python "$TARGET_DIR/serving/kaggle_master_pipeline.py" eval \
            --adapter "${ADAPTER_DIR:-$OUT_DIR/stage2_dpo_lora}" \
            --name "${EVAL_NAME:-round1_14b_dpo}" \
            --limit "${EVAL_LIMIT:-0}"
        ;;
    serve)
        python "$TARGET_DIR/serving/kaggle_master_pipeline.py" serve --adapter "${ADAPTER_DIR:-$OUT_DIR/stage2_dpo_lora}"
        ;;
    *)
        echo "Unknown mode: $MODE (use: bge | distill | sft | dpo | train | backup | eval | serve)"
        exit 1
        ;;
esac
