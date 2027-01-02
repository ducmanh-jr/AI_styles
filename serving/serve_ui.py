"""
Bộ hiển thị console sạch, thanh tiến trình theo mốc thật và báo cáo lỗi cấu trúc
cho chế độ `boot.sh serve` (Kaggle 2x T4).

Biến môi trường hỗ trợ:
  - SERVE_LOG=clean|minimal|debug  (mặc định: clean)
  - SERVE_LIVE_FEED=1|0            (mặc định: 1 — chỉ ở clean)
  - SERVE_FEED_HEALTH=0|1          (mặc định: 0 — ẩn ping /health nền)
  - SERVE_WARMUP=1|0               (mặc định: 1 — warmup 1 token ở bước [5/5])
  - SERVE_HEARTBEAT_SEC=0          (mặc định: 0 — tắt; đặt 300 để báo mỗi 5 phút)
  - SERVE_ASCII=0|1                (mặc định: 0 — dùng ký tự Unicode █/░ và ╔═╗)

Bảo mật:
  - TUYỆT ĐỐI không in hay ghi log giá trị STYLIST_LLM_API_KEY, GH_TOKEN, Bearer token.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

_SECRET_FLAG_RE = re.compile(r"(--api-key(?:\s+|=))([^\s\"']+)", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Authorization\s*:\s*Bearer\s+)([^\s\"']+)", re.IGNORECASE)
_GH_PAT_RE = re.compile(r"(gh[pousr]_[A-Za-z0-9_]{12,}|github_pat_[A-Za-z0-9_]{12,})")
_TRYCLOUDFLARE_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
_CF_PROTO_RE = re.compile(r"protocol[=\s:\"']+(http2|quic)", re.IGNORECASE)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_VLLM_MEM_RE = re.compile(r"Model loading took\s+([0-9.]+\s*GiB)(?:\s+memory\s+and\s+([0-9.]+\s*seconds))?", re.IGNORECASE)
_VLLM_CKPT_RE = re.compile(r"Checkpoint size:\s*([0-9.]+\s*GiB)", re.IGNORECASE)
_VLLM_SHARD_RE = re.compile(r"Loading safetensors checkpoint shards:\s*(\d+)%", re.IGNORECASE)
_ACCESS_LOG_RE = re.compile(
    r'"(?P<method>GET|POST|PUT|DELETE|HEAD|OPTIONS)\s+(?P<path>/[^\s?"]*)'
    r'(?:\?[^\s"]*)?\s+HTTP/[0-9.]+"\s+(?P<status>\d{3})'
)

ERROR_DIAGNOSIS_RULES: list[tuple[re.Pattern[str], str, str]] = [
    (
        re.compile(r"CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError", re.IGNORECASE),
        "Thiếu VRAM GPU (CUDA Out Of Memory).",
        "Restart Session Kaggle để giải phóng VRAM cũ, kiểm tra Accelerator là GPU T4 x2 rồi chạy lại.",
    ),
    (
        re.compile(r"No CUDA GPUs are available|torch\.cuda|CUDA error|nvidia-smi.*failed", re.IGNORECASE),
        "Không phát hiện GPU CUDA khả dụng.",
        "Vào Settings -> Accelerator -> chọn GPU T4 x2 rồi chạy lại.",
    ),
    (
        re.compile(r"Address already in use|Errno 98", re.IGNORECASE),
        "Cổng mạng (mặc định 8000) đang bị tiến trình cũ chiếm giữ.",
        "Tắt tiến trình vLLM cũ hoặc Restart Session Kaggle rồi chạy lại.",
    ),
    (
        re.compile(r"adapter_config\.json|Adapter.*not found|No such file.*lora", re.IGNORECASE),
        "Thiếu file trọng số LoRA (adapter_config.json).",
        "Kiểm tra lại asset stage2_dpo_lora.tar.gz trên GitHub Release v1-artifacts hoặc truyền ADAPTER_DIR đúng.",
    ),
    (
        re.compile(r"401 Unauthorized|Invalid.*token|Bad credentials", re.IGNORECASE),
        "Lỗi xác thực token / API Key (HTTP 401).",
        "Kiểm tra lại GH_TOKEN (nếu repo private) hoặc STYLIST_LLM_API_KEY.",
    ),
    (
        re.compile(r"404 Not Found.*releases|HTTP 404", re.IGNORECASE),
        "Không tìm thấy artifact hoặc tài nguyên (HTTP 404).",
        "Kiểm tra tag Release v1-artifacts và tên file stage2_dpo_lora.tar.gz trên GitHub.",
    ),
    (
        re.compile(r"ModuleNotFoundError|No module named", re.IGNORECASE),
        "Thiếu thư viện Python cần thiết.",
        "Xóa /tmp/.ai_styles_deps_ok để boot.sh cài lại requirements.txt hoặc kiểm tra xung đột gói.",
    ),
    (
        re.compile(r"NCCL|distributed_init_method|all-reduce", re.IGNORECASE),
        "Lỗi giao tiếp đa GPU (NCCL / tensor-parallel=2).",
        "Đảm bảo Kaggle đang cấp đủ 2 GPU T4; thử Restart Session nếu NCCL bị treo.",
    ),
    (
        re.compile(r"Name or service not known|Temporary failure in name resolution|Failed to connect|Connection refused", re.IGNORECASE),
        "Lỗi kết nối mạng hoặc dịch vụ cục bộ chưa phản hồi.",
        "Bật Internet trong Kaggle Settings rồi kiểm tra lại log chi tiết bên dưới.",
    ),
    (
        re.compile(r"value is not a valid|unrecognized arguments|error: argument", re.IGNORECASE),
        "Sai tham số dòng lệnh truyền cho vLLM/cloudflared.",
        "Kiểm tra phiên bản vLLM vừa cài và đối chiếu flag trong serving/kaggle_master_pipeline.py.",
    ),
    (
        re.compile(r"TimeoutError|did not become ready|timed out", re.IGNORECASE),
        "Quá thời gian chờ khởi động.",
        "Xem log vLLM bên dưới để biết tiến trình dừng ở khâu tải model, biên dịch CUDA Graph hay bị treo.",
    ),
]


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs}h {rem_m:02d}m {rem:02d}s"


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text or "")


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    out = strip_ansi(text or "")
    for secret in extra_secrets:
        s = (secret or "").strip()
        if s and len(s) >= 4:
            out = out.replace(s, "***")
    for env_name in ("STYLIST_LLM_API_KEY", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN"):
        val = (os.getenv(env_name) or "").strip()
        if val and len(val) >= 4:
            out = out.replace(val, "***")
    out = _SECRET_FLAG_RE.sub(r"\1***", out)
    out = _BEARER_RE.sub(r"\1***", out)
    out = _GH_PAT_RE.sub("***", out)
    return out


def get_serve_log_mode() -> str:
    raw = (os.getenv("SERVE_LOG") or "clean").strip().lower()
    if raw in ("clean", "minimal", "debug"):
        return raw
    return "clean"


def _is_ascii() -> bool:
    return (os.getenv("SERVE_ASCII") or "0").strip().lower() in ("1", "true", "yes")


def render_bar(pct: int, width: int = 20) -> str:
    clamped = max(0, min(100, int(round(pct))))
    filled = int(round(width * clamped / 100.0))
    empty = width - filled
    if _is_ascii():
        return f"[{'#' * filled}{'-' * empty}] {clamped:3d}%"
    return f"[{'█' * filled}{'░' * empty}] {clamped:3d}%"


def read_git_info(repo_dir: Path) -> dict[str, str]:
    info = {"repo": "ducmanh-jr/AI_styles", "branch": "main", "commit": "unknown", "date": ""}
    if not (repo_dir / ".git").exists():
        return info
    def _git(*args: str) -> str:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        return res.stdout.strip() if res.returncode == 0 else ""

    short = _git("rev-parse", "--short", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    cdate = _git("show", "-s", "--format=%cs", "HEAD")
    origin = _git("remote", "get-url", "origin")
    if short:
        info["commit"] = short
    if branch and branch != "HEAD":
        info["branch"] = branch
    if cdate:
        info["date"] = cdate
    m = re.search(r"github\.com[:/]([^/\s]+/[^/\s]+?)(?:\.git)?$", origin)
    if m:
        info["repo"] = m.group(1)
    return info


def read_gpu_info() -> dict[str, Any]:
    out: dict[str, Any] = {
        "available": False,
        "count": 0,
        "name": "N/A",
        "used_gb": 0.0,
        "total_gb": 0.0,
        "temp_c": None,
        "summary": "Không phát hiện GPU",
        "raw": "",
    }
    if shutil.which("nvidia-smi") is None:
        return out
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return out
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        used_mb = 0.0
        total_mb = 0.0
        temps: list[int] = []
        name = "GPU"
        for ln in lines:
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 3:
                name = parts[0]
                used_mb += float(parts[1])
                total_mb += float(parts[2])
            if len(parts) >= 4:
                try:
                    temps.append(int(float(parts[3])))
                except ValueError:
                    pass
        used_gb = used_mb / 1024.0
        total_gb = total_mb / 1024.0
        count = len(lines)
        avg_temp = int(round(sum(temps) / len(temps))) if temps else None
        temp_part = f" · {avg_temp}°C" if avg_temp is not None else ""
        out.update(
            {
                "available": True,
                "count": count,
                "name": name,
                "used_gb": round(used_gb, 1),
                "total_gb": round(total_gb, 1),
                "temp_c": avg_temp,
                "summary": f"{count}x {name} · VRAM {used_gb:.1f} / {total_gb:.1f} GB{temp_part}",
                "raw": proc.stdout.strip(),
            }
        )
    except Exception:
        pass
    return out


def read_env_info() -> dict[str, str]:
    py_ver = platform.python_version()
    vllm_ver = "N/A"
    torch_ver = "N/A"
    cuda_ver = "N/A"
    try:
        import importlib.metadata as md

        try:
            vllm_ver = md.version("vllm")
        except Exception:
            pass
        try:
            torch_ver = md.version("torch").split("+")[0]
        except Exception:
            pass
    except Exception:
        pass
    if shutil.which("nvidia-smi") is not None:
        try:
            proc = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False, timeout=4)
            m = re.search(r"CUDA Version:\s*([0-9.]+)", proc.stdout or "")
            if m:
                cuda_ver = m.group(1)
        except Exception:
            pass
    return {"python": py_ver, "vllm": vllm_ver, "torch": torch_ver, "cuda": cuda_ver}


def read_adapter_info(adapter_dir: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "r": "?",
        "alpha": "?",
        "dtype": "float16",
        "size_mb": 0.0,
        "base_model": "Qwen/Qwen2.5-14B-Instruct-AWQ",
        "has_manifest": False,
    }
    cfg_path = adapter_dir / "adapter_config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            info["r"] = cfg.get("r", "?")
            info["alpha"] = cfg.get("lora_alpha", "?")
        except Exception:
            pass
    manifest_path = adapter_dir.parent / "weights_manifest.json"
    if manifest_path.exists():
        info["has_manifest"] = True
        try:
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            if mf.get("dtype"):
                info["dtype"] = str(mf["dtype"])
        except Exception:
            pass
    if adapter_dir.exists():
        total_bytes = sum(p.stat().st_size for p in adapter_dir.rglob("*") if p.is_file())
        info["size_mb"] = round(total_bytes / (1024 * 1024), 1)
    return info


def read_system_snapshot(extra_paths: Iterable[Path] = ()) -> dict[str, str]:
    snap: dict[str, str] = {"platform": platform.platform()}
    # Disk free space
    checked: set[str] = set()
    disk_parts: list[str] = []
    for p in list(extra_paths) + [Path("/tmp"), Path("/kaggle/working")]:
        try:
            if not p.exists():
                continue
            key = str(p.resolve())
            if key in checked:
                continue
            checked.add(key)
            usage = shutil.disk_usage(p)
            disk_parts.append(f"{p}={usage.free / (1024**3):.1f}GB free")
        except Exception:
            pass
    if disk_parts:
        snap["disk"] = ", ".join(disk_parts)
    # RAM (Linux /proc/meminfo)
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            vals: dict[str, int] = {}
            for ln in meminfo.read_text(encoding="utf-8").splitlines():
                if ":" in ln:
                    k, rest = ln.split(":", 1)
                    num = rest.strip().split()[0]
                    if num.isdigit():
                        vals[k] = int(num)
            if "MemAvailable" in vals and "MemTotal" in vals:
                snap["ram"] = f"{vals['MemAvailable'] / (1024**2):.1f} / {vals['MemTotal'] / (1024**2):.1f} GB free"
        except Exception:
            pass
    gpu = read_gpu_info()
    snap["gpu"] = gpu["summary"]
    return snap


def diagnose_log(text: str) -> tuple[str, str] | None:
    for rx, reason, hint in ERROR_DIAGNOSIS_RULES:
        if rx.search(text or ""):
            return reason, hint
    return None


def extract_error_excerpt(log_path: Path | None, tail_lines: int = 120, max_lines: int = 240) -> str:
    """Trích xuất đầy đủ thông tin lỗi cho AI đọc: giữ trọn Traceback cuối cùng + tối đa tail_lines dòng cuối."""
    if log_path is None or not log_path.exists():
        return "(không có file log)"
    try:
        raw = log_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return f"(không đọc được file log {log_path}: {exc})"
    lines = strip_ansi(raw).splitlines()
    if not lines:
        return "(file log rỗng)"

    start = max(0, len(lines) - tail_lines)
    # Nếu có Traceback gần cuối nhưng bắt đầu sớm hơn tail_lines, kéo điểm bắt đầu về dòng Traceback
    tb_indices = [i for i, ln in enumerate(lines) if "Traceback (most recent call last):" in ln]
    if tb_indices:
        last_tb = tb_indices[-1]
        if last_tb < start and (len(lines) - last_tb) <= max_lines:
            start = last_tb

    excerpt = lines[start:]
    if len(excerpt) > max_lines:
        excerpt = excerpt[-max_lines:]
    return "\n".join(excerpt)


def parse_cloudflared_url(line: str) -> str | None:
    m = _TRYCLOUDFLARE_RE.search(line or "")
    return m.group(0) if m else None


def parse_cloudflared_proto(line: str) -> str | None:
    m = _CF_PROTO_RE.search(line or "")
    return m.group(1).upper() if m else None


class VllmProgressParser:
    """Đọc các mốc khởi động THẬT từ log vLLM để hiển thị thanh tiến trình chính xác."""

    def __init__(self) -> None:
        self.pct = 30
        self._seen: set[str] = set()
        self.ckpt_size: str = ""
        self.loaded_mem: str = ""
        self.loaded_sec: str = ""

    def feed_line(self, line: str) -> list[tuple[int, str]]:
        events: list[tuple[int, str]] = []
        clean = strip_ansi(line).strip()
        if not clean:
            return events

        m_ckpt = _VLLM_CKPT_RE.search(clean)
        if m_ckpt:
            self.ckpt_size = m_ckpt.group(1)

        if "engine" not in self._seen and (
            "Initializing a V1 LLM engine" in clean or "Initializing an LLM engine" in clean
        ):
            self._seen.add("engine")
            self.pct = max(self.pct, 38)
            events.append((self.pct, "Đã nạp cấu hình & khởi tạo engine song song (TP=2)"))

        m_sh = _VLLM_SHARD_RE.search(clean)
        if m_sh and "shards_start" not in self._seen:
            self._seen.add("shards_start")
            self.pct = max(self.pct, 52)
            size_part = f" ({self.ckpt_size})" if self.ckpt_size else ""
            events.append((self.pct, f"Đang tải trọng số nền Qwen2.5-14B-Instruct-AWQ{size_part}"))

        m_mem = _VLLM_MEM_RE.search(clean)
        if m_mem and "loaded" not in self._seen:
            self._seen.add("loaded")
            self.loaded_mem = m_mem.group(1)
            self.loaded_sec = m_mem.group(2) or ""
            self.pct = max(self.pct, 68)
            time_part = f" · {self.loaded_sec}" if self.loaded_sec else ""
            events.append((self.pct, f"Đã nạp trọng số & LoRA ({self.loaded_mem}/GPU{time_part})"))

        if "cudagraph" not in self._seen and (
            "Capturing CUDA graphs" in clean
            or "Graph capturing finished" in clean
            or ("cudagraph" in clean.lower() and "warmup" in clean.lower() and "enginecore" not in clean.lower())
            or "Compiling a graph" in clean
        ):
            self._seen.add("cudagraph")
            self.pct = max(self.pct, 80)
            events.append((self.pct, "Đang biên dịch & chụp CUDA Graphs..."))

        return events


class LiveFeedParser:
    """Rút gọn log truy cập HTTP của vLLM thành 1 dòng gọn sạch cho LIVE FEED."""

    def __init__(self, include_health: bool = False) -> None:
        self.include_health = include_health
        self.total_requests = 0
        self.ok_requests = 0
        self.err_requests = 0

    def feed_line(self, line: str) -> str | None:
        clean = strip_ansi(line).strip()
        m = _ACCESS_LOG_RE.search(clean)
        if not m:
            return None
        method = m.group("method")
        path = m.group("path")
        status = int(m.group("status"))

        self.total_requests += 1
        if 200 <= status < 400:
            self.ok_requests += 1
        else:
            self.err_requests += 1

        if not self.include_health and path in ("/health", "/favicon.ico"):
            return None

        now = datetime.now().strftime("%H:%M:%S")
        tag = "OK" if 200 <= status < 400 else "ERR"
        return f"  {now}  #{self.total_requests:<3d} {method:<4s} {path:<22s} {status} {tag}  (tổng: {self.total_requests} req)"


class ServeUI:
    """Quản lý hiển thị dashboard `clean` / `minimal` / `debug` và báo cáo lỗi AI-ready."""

    def __init__(self, mode: str | None = None, stream: Any = None) -> None:
        self.mode = mode if mode in ("clean", "minimal", "debug") else get_serve_log_mode()
        self.stream = stream or sys.stdout
        self.ascii = _is_ascii()

    def _p(self, text: str = "") -> None:
        print(text, file=self.stream, flush=True)

    def _branch(self, last: bool = False) -> str:
        if self.ascii:
            return "`- " if last else "|- "
        return "└─ " if last else "├─ "

    def _rule(self, char: str = "═", width: int = 64) -> str:
        c = ("=" if char == "═" else "-") if self.ascii else char
        return c * width

    def print_header(self, git_info: dict[str, str], env_info: dict[str, str], gpu_info: dict[str, Any]) -> None:
        commit_line = f"{git_info['commit']} ({git_info['branch']})"
        if git_info.get("date"):
            commit_line += f" · {git_info['date']}"

        if self.mode == "minimal":
            self._p(f"Aethelgard AI Stylist | {git_info['repo']} | {commit_line}")
            return

        top = f"+{'-' * 62}+" if self.ascii else f"╔{'═' * 62}╗"
        bot = f"+{'-' * 62}+" if self.ascii else f"╚{'═' * 62}╝"
        self._p(top)
        self._p("  Aethelgard AI Stylist")
        self._p(f"  GitHub: {git_info['repo']}")
        self._p(f"  Commit: {commit_line}")
        self._p(bot)
        self._p(
            f"  Môi trường: Python {env_info['python']} · vLLM {env_info['vllm']} "
            f"· PyTorch {env_info['torch']} · CUDA {env_info['cuda']}"
        )
        self._p(f"  Phần cứng:  {gpu_info['summary']} · Chế độ log: {self.mode}")
        self._p()

    def stage_header(self, step: int, total: int, title: str, suffix: str = "") -> None:
        if self.mode != "clean":
            return
        tail = f" {suffix}" if suffix else ""
        self._p(f"[{step}/{total}] {title}{tail}")

    def stage_sub(self, text: str, last: bool = False) -> None:
        if self.mode != "clean":
            return
        self._p(f"      {self._branch(last)}{text}")

    def stage_bar(self, pct: int) -> None:
        if self.mode != "clean":
            return
        self._p(f"      {render_bar(pct)}")
        self._p()

    def print_ready_dashboard(
        self,
        *,
        public_url: str,
        model_name: str,
        adapter_info: dict[str, Any],
        gpu_info: dict[str, Any],
        startup_seconds: float,
        vllm_log: Path,
        cf_log: Path,
        show_live_feed_header: bool = True,
    ) -> None:
        if self.mode == "minimal":
            self._p(f"{render_bar(100)}  {public_url}")
            return

        sep = self._rule("═", 64)
        dot = "*" if self.ascii else "●"
        alpha_sym = "alpha=" if self.ascii else "α="
        self._p(sep)
        self._p(f"  TRẠNG THÁI:   {dot} SẴN SÀNG PHỤC VỤ")
        self._p(f"  URL:          {public_url}")
        self._p(f"  API Base:     {public_url}/v1")
        self._p(f"  Model:        {model_name}  (base: {adapter_info.get('base_model', 'Qwen2.5-14B-AWQ')})")
        self._p(
            f"  Adapter:      LoRA r={adapter_info['r']} · {alpha_sym}{adapter_info['alpha']} "
            f"· {adapter_info['size_mb']:.1f} MB · {adapter_info['dtype']}"
        )
        self._p("  Cấu hình:     ctx 8,192 · TP=2 · hermes tool-call · cache ON")
        self._p("  Bảo mật:      Bearer API Key (đã bật · ẩn giá trị)")
        self._p(f"  Phần cứng:    {gpu_info['summary']}")
        self._p(f"  Khởi động:    {format_duration(startup_seconds)}")
        self._p(f"  Log chi tiết: {vllm_log} | {cf_log}")
        self._p(sep)
        if show_live_feed_header:
            self._p()
            self._p("[LIVE FEED]")

    def print_shutdown(
        self,
        *,
        uptime_seconds: float,
        total_req: int,
        ok_req: int,
        err_req: int,
        gpu_info: dict[str, Any],
    ) -> None:
        if self.mode == "minimal":
            self._p(f"[DỪNG] Uptime {format_duration(uptime_seconds)} · {total_req} req")
            return
        self._p()
        self._p("[DỪNG] Đã tắt vLLM & Cloudflare Tunnel.")
        self._p(f"       {self._branch(False)}Thời gian hoạt động: {format_duration(uptime_seconds)}")
        self._p(
            f"       {self._branch(False)}Tổng request xử lý:  {total_req} "
            f"({ok_req} thành công · {err_req} lỗi)"
        )
        self._p(f"       {self._branch(False)}VRAM sau khi dọn:    {gpu_info['used_gb']:.1f} / {gpu_info['total_gb']:.1f} GB")
        self._p(f"       {self._branch(True)}Trạng thái:          Sạch sẽ")

    def emit_error_report(
        self,
        *,
        step_label: str,
        pct: int,
        exit_code: int | str,
        error_message: str,
        cmd_redacted: str = "",
        log_path: Path | None = None,
        extra_logs: Iterable[tuple[str, Path]] = (),
        extra_secrets: Iterable[str] = (),
        repo_dir: Path | None = None,
        tail_lines: int = 120,
    ) -> None:
        """In báo cáo lỗi đầy đủ, có cấu trúc và đã che secret để dán trực tiếp cho AI chẩn đoán."""
        excerpt = redact_secrets(extract_error_excerpt(log_path, tail_lines=tail_lines), extra_secrets)
        diagnosis = diagnose_log(f"{error_message}\n{excerpt}")
        git_info = read_git_info(repo_dir) if repo_dir else read_git_info(Path.cwd())
        env_info = read_env_info()
        snap = read_system_snapshot([log_path.parent] if log_path else ())
        safe_msg = redact_secrets(error_message, extra_secrets)
        safe_cmd = redact_secrets(cmd_redacted, extra_secrets)

        self._p()
        self._p(f"[{step_label}] THẤT BẠI (mã lỗi {exit_code})")
        if self.mode == "clean":
            self._p(f"      {render_bar(pct)}  (dừng tại {step_label})")
        self._p()
        self._p("=== AETHELGARD ERROR REPORT ===")
        self._p(f"time:       {datetime.now().isoformat(timespec='seconds')}")
        self._p(f"repo:       {git_info['repo']} @ {git_info['commit']} ({git_info['branch']})")
        self._p(f"step:       {step_label}")
        self._p(f"exit_code:  {exit_code}")
        self._p(f"error:      {safe_msg}")
        if safe_cmd:
            self._p(f"command:    {safe_cmd}")
        self._p(
            f"env:        python={env_info['python']} vllm={env_info['vllm']} "
            f"torch={env_info['torch']} cuda={env_info['cuda']}"
        )
        for k, v in snap.items():
            self._p(f"{k}:{' ' * max(1, 11 - len(k))}{v}")
        if diagnosis:
            reason, hint = diagnosis
            self._p(f"diagnosis:  {reason}")
            self._p(f"suggestion: {hint}")
        if log_path is not None:
            self._p(f"--- LOG ({log_path}) ---")
            self._p(excerpt)
        for label, p in extra_logs:
            if p and p.exists():
                extra_txt = redact_secrets(extract_error_excerpt(p, tail_lines=60), extra_secrets)
                self._p(f"--- EXTRA LOG: {label} ({p}) ---")
                self._p(extra_txt)
        self._p("=== END ERROR REPORT ===")
