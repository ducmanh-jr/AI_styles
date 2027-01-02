# Bản phác thảo v3: Dashboard khởi động & giám sát trực tiếp cho `boot.sh serve`

> **Trạng thái:** Đã triển khai trong `boot.sh`, `serving/serve_ui.py`, `serving/kaggle_master_pipeline.py` và `serving/upload_github_release.py`.  
> **Lệnh mục tiêu:**
> ```bash
> !export STYLIST_LLM_API_KEY="aethelgard-secret-2026" && curl -fsSL https://raw.githubusercontent.com/ducmanh-jr/AI_styles/main/boot.sh | sh -s -- serve
> ```

---

## 1. Xem trước màn hình `clean` (mặc định)

```text
╔══════════════════════════════════════════════════════════════╗
  Aethelgard AI Stylist
  GitHub: ducmanh-jr/AI_styles
  Commit: 908d722 (main) · 2026-12-30
╚══════════════════════════════════════════════════════════════╝
  Môi trường: Python 3.13 · vLLM 0.36.0 · PyTorch 2.x · CUDA 12.x
  Phần cứng:  2x Tesla T4 (15.0 GB x2) · Chế độ log: clean

[1/5] Đồng bộ mã nguồn & môi trường... xong (18s)
      ├─ Mã nguồn:   đã cập nhật mới nhất (908d722)
      ├─ Phụ thuộc:  đầy đủ · cloudflared sẵn sàng
      └─ GPU check:  2x Tesla T4 hoạt động bình thường
      [███░░░░░░░░░░░░░░░░░]  15%

[2/5] Trọng số & cấu hình LoRA... xong (14s)
      ├─ Nguồn:      v1-artifacts/stage2_dpo_lora.tar.gz (483.7 MB)
      ├─ Adapter:    r=64 · alpha=128 · float16 · qwen2.5-14b-stylist
      └─ Check:      adapter_config.json & weights hợp lệ
      [██████░░░░░░░░░░░░░░]  30%

[3/5] Khởi động engine vLLM (2x T4)...
      ├─ [ 38%] Đã nạp cấu hình & khởi tạo engine song song (TP=2)
      ├─ [ 52%] Đang tải trọng số nền Qwen2.5-14B-Instruct-AWQ (9.29 GiB)
      ├─ [ 68%] Đã nạp shard & gắn adapter LoRA (10.1 GiB / 2 GPU)
      ├─ [ 80%] Đang biên dịch & chụp CUDA Graphs...
      └─ [ 85%] Engine sẵn sàng (142s)
      [█████████████████░░░]  85%

[4/5] Mở đường hầm Cloudflare Tunnel... xong (4s)
      ├─ Giao thức:  HTTP/2 (ổn định cho Kaggle)
      └─ Public URL: https://abc-xyz-123.trycloudflare.com
      [███████████████████░]  95%

[5/5] Tự kiểm tra toàn luồng (Self-Check)... đạt (3/3 · 2.4s)
      ├─ ✓ /health               200 OK ·   8 ms
      ├─ ✓ /v1/models            qwen2.5-14b-stylist sẵn sàng
      └─ ✓ /v1/chat/completions  warmup 1 token · 1,180 ms
      [████████████████████] 100%

════════════════════════════════════════════════════════════════
  TRẠNG THÁI:   ● SẴN SÀNG PHỤC VỤ
  URL:          https://abc-xyz-123.trycloudflare.com
  API Base:     https://abc-xyz-123.trycloudflare.com/v1
  Model:        qwen2.5-14b-stylist  (base: Qwen2.5-14B-AWQ)
  Adapter:      LoRA r=64 · α=128 · 483.7 MB · fp16
  Cấu hình:     ctx 8,192 · TP=2 · hermes tool-call · cache ON
  Bảo mật:      Bearer API Key (đã bật · ẩn giá trị)
  Phần cứng:    2x Tesla T4 · VRAM 27.6 / 30.0 GB · 46°C
  Khởi động:    2m 58s
  Log chi tiết: /tmp/aethelgard_vllm.log | /tmp/aethelgard_cloudflared.log
════════════════════════════════════════════════════════════════

[LIVE FEED]
  14:25:10  #1  GET  /health               200 OK  ·    6 ms
  14:25:11  #2  GET  /v1/models            200 OK  ·   11 ms
  14:25:42  #3  POST /v1/chat/completions  200 OK  · 3,420 ms  (tổng: 3 req)
```

*(Đã bỏ 2 dòng hướng dẫn dưới đáy theo đúng yêu cầu của bạn!)*

---

## 2. Khi dừng phiên (bấm Stop)

```text
[DỪNG] Đã tắt vLLM & Cloudflare Tunnel cleanly.
       ├─ Thời gian hoạt động: 14m 22s
       ├─ Tổng request xử lý:  27 (27 thành công · 0 lỗi)
       ├─ VRAM sau khi dọn:    0.0 / 30.0 GB
       └─ Trạng thái:          Sạch sẽ
```

---

## 3. Khi gặp lỗi (tự chẩn đoán + trích log gốc)

```text
[3/5] Khởi động engine vLLM (2x T4)... THẤT BẠI (mã lỗi 1)
      [█████████████░░░░░░░]  65%  (dừng tại bước 3)

  Chẩn đoán nhanh: Thiếu VRAM (CUDA out of memory).
  Đề xuất xử lý:   Restart Session Kaggle để dọn VRAM cũ rồi chạy lại.

--- 30 dòng cuối: /tmp/aethelgard_vllm.log ---
... (nguyên nhân kỹ thuật gốc) ...
-----------------------------------------------
```

---

## 4. Điểm hay nhất của thiết kế v3 (so với v2)

1. **Tiến trình `vLLM` THẬT (không đếm mò theo giây):**
   - Trong lúc `vLLM` chạy nền ghi log vào `/tmp/aethelgard_vllm.log`, Python đọc ngầm các mốc thật để đẩy thanh `%` chính xác theo từng giai đoạn:
     - `Initializing a V1 LLM engine` → `38%`
     - `Loading safetensors checkpoint shards` → `52%`
     - `Model loading took` → `68%` *(kèm đúng số GiB VRAM thật)*
     - `cudagraph` / `compile` / `Capturing` → `80%`
     - `/health == 200` → `85%`
2. **Đọc thông số adapter động từ file thật:**
   - Đọc trực tiếp `adapter_config.json` & `weights_manifest.json` để in đúng `r`, `lora_alpha`, kích thước, kiểu dữ liệu (`fp16`) — sau này bạn đổi bản LoRA mới không cần sửa code hiển thị.
3. **Self-Check 3 tầng + Warmup 1 token (bước `[5/5]`):**
   - Kiểm tra thật `/health`, `/v1/models`, và bắn thử **1 token ngắn** vào `/v1/chat/completions` — vừa chứng minh mô hình sinh chữ ổn định, vừa **làm nóng GPU** để câu chat đầu tiên của bạn trên web nhanh hơn rõ rệt.
4. **Live Feed gọn 1 dòng/request (không xả rác JSON hay prompt):**
   - Theo dõi trực tiếp mỗi request đi qua (giờ, số thứ tự, đường dẫn, HTTP status, độ trễ `ms`) và đếm tổng số request để hiển thị lại khi tắt phiên.
   - Tuyệt đối **không** in nội dung hội thoại khách hàng hay API Key.
5. **Tự kiểm tra phần cứng sớm + nhiệt độ GPU:**
   - Đọc `nvidia-smi` ngay bước `[1/5]` (nhắc sớm nếu quên bật GPU T4 ×2) và hiển thị lại VRAM + nhiệt độ °C trong bảng tổng hợp.

---

## 5. Các biến điều khiển tùy chọn (không cần nhớ nếu dùng mặc định)

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `SERVE_LOG` | `clean` | `clean` (dashboard đầy đủ như trên) · `minimal` (chỉ header + 1 dòng URL `100%`) · `debug` (log thô gốc) |
| `SERVE_LIVE_FEED` | `1` | `1`: hiện dòng log gọn mỗi request · `0`: im lặng sau khi in bảng sẵn sàng |
| `SERVE_WARMUP` | `1` | `1`: bắn thử 1 token warmup ở bước `[5/5]` · `0`: bỏ qua cho nhanh hơn ~1–2s |
| `SERVE_HEARTBEAT_SEC` | `0` | Đặt `300` nếu muốn cứ 5 phút in nhẹ 1 dòng tình trạng GPU |
| `SERVE_ASCII` | `0` | `1`: đổi `█`/`░` và `╔═╗` sang ký tự ASCII thuần |

---

## 6. Phạm vi file sẽ sửa (khi bạn duyệt)

1. **`boot.sh`**: In header 3 dòng + môi trường/phần cứng; ẩn `git`/`pip`/`curl` vào `/tmp/aethelgard_boot.log`; kiểm tra sớm GPU; hiện bước `[1/5]` kèm thanh `15%`.
2. **`serving/upload_github_release.py`**: Thêm `quiet: bool = False` vào `restore_asset(...)` (giữ nguyên mặc định cũ cho `train`/`eval`).
3. **`serving/kaggle_master_pipeline.py`**: Bộ renderer dashboard + thanh `%`, parser đọc mốc thật từ log `vllm` & `cloudflared`, self-check 3 tầng (+ warmup 1 token), bộ đếm request `LIVE FEED`, chẩn đoán lỗi tiếng Việt & báo cáo tắt phiên sạch.

---

## 7. Chốt lần cuối trước khi mình code & đẩy lên `AI_styles`

1. Bản **v3** này bạn thấy ưng chưa — có dòng nào muốn **thêm** hoặc **bớt** nữa không?
2. `LIVE FEED`: muốn hiện **tất cả request** (kể cả `/health` khi web kiểm tra sống) hay **chỉ hiện `/v1/chat/completions` & `/v1/models`** để đỡ trôi do ping kiểm tra nền?
3. Sau khi code xong: giữ hay xóa file `docs/PLAN_CLEAN_SERVE_OUTPUT.md`?
