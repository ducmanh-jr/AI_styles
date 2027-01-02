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

# Chạy lệnh dài (như pip install vllm) ở chế độ nền, mỗi 15s báo 1 dòng ngắn kèm gói mới nhất
run_quiet_live() {
    step_name="$1"
    label="$2"
    shift 2
    t0="$(date +%s)"
    if [ "$SERVE_LOG" = "clean" ]; then
        printf '      ├─ %s...\n' "$label"
    fi
    "$@" >>"$BOOT_LOG" 2>&1 &
    pid=$!
    last_tick="$t0"
    while kill -0 "$pid" 2>/dev/null; do
        sleep 3
        now="$(date +%s)"
        if [ "$SERVE_LOG" = "clean" ] && [ $((now - last_tick)) -ge 15 ]; then
            last_tick="$now"
            elapsed=$((now - t0))
            hint="$(grep -E '^(Collecting|Downloading|Installing collected|Successfully built)' "$BOOT_LOG" 2>/dev/null | tail -n 1 | cut -c1-56 || true)"
            if [ -n "$hint" ]; then
                printf '      │  ... (%ss) %s\n' "$elapsed" "$hint"
            else
                printf '      │  ... đang xử lý (%ss)\n' "$elapsed"
            fi
        fi
    done
    if wait "$pid"; then
        dur=$(( $(date +%s) - t0 ))
        if [ "$SERVE_LOG" = "clean" ]; then
            printf '      ├─ %s: xong (%ss)\n' "$label" "$dur"
        fi
    else
        rc=$?
        boot_error_report "$step_name" "$rc" "Lệnh thất bại: $*"
    fi
}

if [ "$CLEAN_SERVE" -eq 0 ]; then
    echo "=== [Aethelgard AI_styles Boot] repo=$REPO_URL branch=$BRANCH mode=$MODE ==="
else
    if [ "$SERVE_LOG" = "clean" ]; then
        printf 'Đang đồng bộ mã nguồn từ %s...\n' "$REPO_URL"
    fi
fi

# 1. Đồng bộ repo (chỉ ~2 giây)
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

# 2. Nếu CLEAN_SERVE: in Header 3 dòng + GPU check NGAY LẬP TỨC (trước khi pip chạy 2-3 phút!)
if [ "$CLEAN_SERVE" -eq 1 ]; then
    if [ "${SKIP_GPU_CHECK:-0}" != "1" ]; then
        if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
            boot_error_report "1/5" 1 "Không phát hiện GPU CUDA. Vào Kaggle Settings -> Accelerator -> chọn GPU T4 x2 rồi chạy lại."
        fi
    fi

    export SERVE_LOG
    export AI_STYLES_START_TS="$START_TS"
    export AI_STYLES_HEADER_SHOWN=1
    python -c '
import sys
from pathlib import Path
sys.path.insert(0, str(Path("serving")))
from serve_ui import ServeUI, read_env_info, read_git_info, read_gpu_info
ui = ServeUI()
git_info = read_git_info(Path("."))
gpu_info = read_gpu_info()
commit = git_info["commit"]
gpu_summary = gpu_info["summary"]
ui.print_header(git_info, read_env_info(), gpu_info)
ui.stage_header(1, 5, "Đồng bộ mã nguồn & môi trường...")
ui.stage_sub(f"Mã nguồn:   đã cập nhật mới nhất ({commit})")
ui.stage_sub(f"GPU check:  {gpu_summary}")
'
fi

# 3. Cài đặt phụ thuộc & cloudflared (hiển thị tiến độ trực tiếp khi chạy lần đầu!)
if [ ! -f "/tmp/.ai_styles_deps_ok" ]; then
    if [ "$CLEAN_SERVE" -eq 1 ]; then
        run_quiet_live "1/5" "Cài thư viện (vllm, transformers, ...) lần đầu ~2-3 phút" sh -c 'pip install -q --upgrade pip && pip install -r "'"$TARGET_DIR"'/requirements.txt"'
        if ! command -v cloudflared >/dev/null 2>&1; then
            run_quiet_live "1/5" "Tải cloudflared" sh -c 'curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared'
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
else
    if [ "$CLEAN_SERVE" -eq 1 ] && [ "$SERVE_LOG" = "clean" ]; then
        printf '      ├─ Phụ thuộc:  đã có sẵn (cache)\n'
    fi
fi

if [ "$CLEAN_SERVE" -eq 1 ]; then
    BOOT_ELAPSED=$(( $(date +%s) - START_TS ))
    export AI_STYLES_BOOT_ELAPSED="$BOOT_ELAPSED"
    python -c '
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path("serving")))
from serve_ui import ServeUI, read_env_info
ui = ServeUI()
sec = os.getenv("AI_STYLES_BOOT_ELAPSED", "0")
vllm_ver = read_env_info()["vllm"]
extra = f" · vLLM {vllm_ver}" if vllm_ver != "N/A" else ""
ui.stage_sub(f"Hoàn tất môi trường ({sec}s){extra}", last=True)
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
