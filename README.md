# Aethelgard AI Stylist

<p align="center">
  <strong>Trợ lý phối đồ cá nhân thông minh cho sàn thương mại điện tử thời trang cao cấp Aethelgard Mall</strong>
</p>

<p align="center">
  <img alt="Catalog" src="https://img.shields.io/badge/Catalog-4.200%20SP%20%C2%B7%2012.240%20bi%E1%BA%BFn%20th%E1%BB%83-6d58b8?style=flat-square" />
  <img alt="Recall@10" src="https://img.shields.io/badge/Recall%4010-100%25-10b981?style=flat-square" />
  <img alt="Model" src="https://img.shields.io/badge/Model-Qwen2.5--14B%20%2B%20rsLoRA%20%2B%20DPO-4f86d6?style=flat-square" />
  <img alt="Injection Defense" src="https://img.shields.io/badge/Prompt%20Injection%20Defense-100%25-0ea5e9?style=flat-square" />
</p>

<p align="center">
  <a href="docs/BAO_CAO.md"><strong>📘 Báo cáo kỹ thuật</strong></a> ·
  <a href="https://github.com/ducmanh-jr/AI_styles/releases/tag/v1-artifacts"><strong>📦 Trọng số v1-artifacts</strong></a>
</p>

---

## Giới thiệu dự án

Khi mua sắm thời trang trực tuyến, khách hàng thường gặp khó khăn khi **không biết món đồ đang xem phối với gì**, **sản phẩm còn đúng size/màu không**, hay **tổng giá cả bộ đồ bao nhiêu**. Trong khi đó, các chatbot AI thông thường lại dễ *bịa* sản phẩm, báo sai tồn kho hoặc nhanh chóng quên ngữ cảnh khi trò chuyện nhiều lượt.

**Aethelgard AI Stylist (`AI_styles`)** được xây dựng để giải quyết trọn vẹn bài toán đó:
- Đóng vai trò **một trợ lý phối đồ ngay trên trang sản phẩm** (và có thể chạy như một web Studio độc lập tại `http://localhost:8000`).
- **Tất cả thông tin giao dịch** (tên, giá, màu, size, tồn kho, tổng tiền, bộ sưu tập) được truy xuất trực tiếp từ kho dữ liệu thật của **Aethelgard Mall** (`4.200` sản phẩm, `12.240` biến thể).
- **Khả năng tư vấn phong cách, phân tích dáng người và hội thoại tự nhiên** được vận hành bởi mô hình **`Qwen2.5-14B-Instruct`** tự huấn luyện (`SFT rsLoRA → DPO/RPO`, chưng cất từ `Qwen2.5-32B-Instruct-AWQ`) triển khai trên Kaggle `2× Tesla T4`.

---

## Kiến trúc hệ thống

### 1. Quy trình chưng cất & huấn luyện (Offline — Kaggle `2× Tesla T4`)

```mermaid
flowchart LR
    DB[("fashion_mall.db\n4.200 SP · 12.240 biến thể")] --> ENR["Làm giàu Catalog\ncatalog_enriched.jsonl"]
    ENR --> RAG["Hybrid RAG\nBM25 · FTS5 · BGE-M3 · RRF"]
    RAG --> T32["Teacher 32B\nQwen2.5-32B-Instruct-AWQ"]
    T32 --> DS["Dataset SFT & DPO\n(loại trừ 240 SP eval · Quality Gate)"]
    DS --> S1["Stage 1 — SFT\nQwen2.5-14B · rsLoRA r=64, α=128\nNEFTune=5.0 · assistant-only loss"]
    S1 --> S2["Stage 2 — DPO/RPO\nrpo_alpha=0.1 · β=0.1"]
    S2 --> REL["Artifact float16\nstage2_dpo_lora.tar.gz (483,7 MB)"]
```

### 2. Kiến trúc suy luận & phục vụ (Online)

```mermaid
flowchart TD
    U["Khách hàng"] --> FE["AI Stylist Studio (:8000)\nhoặc Next.js Web Chính (:3001)"]
    FE --> API["FastAPI Sidecar\n(stylist_api.py)"]
    API --> AG["StylistAgentV2\n(Memory · Guardrail 3 lớp)"]

    AG --> D1["Nhánh tất định (0,2 – 32 ms)\nBộ sưu tập · Size/Tồn kho · Tổng giá"]
    AG --> D2["Hybrid RAG\nBM25 + FTS5 + BGE-M3 + RRF"]
    D1 --> SQL[("SQLite Read-Only\nfashion_mall.db")]
    D2 --> SQL

    D2 --> LLM["Mức 2 — Kaggle vLLM 0.36.0\nQwen2.5-14B-AWQ + rsLoRA\n(Cloudflare HTTP2 Tunnel)"]
    LLM --> CHK["Guardrail đầu ra\n(Lọc tồn kho · Đúng danh mục · Sửa tổng tiền · Chống trùng)"]
    D1 --> FE
    CHK --> FE
```

| Thành phần | Công nghệ / Cấu hình chính |
|---|---|
| **Teacher (Chưng cất)** | `Qwen/Qwen2.5-32B-Instruct-AWQ` — sinh dữ liệu SFT & DPO 5 kịch bản (8 luồng song song, zero-leakage) |
| **Student (Huấn luyện)** | `Qwen/Qwen2.5-14B-Instruct` — `rsLoRA r=64, α=128, lr=1e-4` → `DPO/RPO lr=2e-5, rpo_alpha=0.1` |
| **Truy hồi (Hybrid RAG)** | `BM25 + SQLite FTS5 + BAAI/bge-m3` trộn bằng `Weighted RRF (k=60)` + `Entity Priority Boost` |
| **Phục vụ (Serving)** | `vLLM 0.36.0` + `Qwen2.5-14B-Instruct-AWQ` + LoRA (`TP=2`, `2× Tesla T4`, kết nối qua `/cloud`) |
| **Trọng số đã xuất bản** | [`stage2_dpo_lora.tar.gz`](https://github.com/ducmanh-jr/AI_styles/releases/tag/v1-artifacts) (`483,7 MB`, `float16`) |

---

## Điểm nổi bật

- **Không bịa dữ liệu (Grounded 100%):** chỉ gợi ý sản phẩm đang còn hàng, đúng giới tính, đúng danh mục và đúng ngân sách.
- **Hội thoại đa lượt liền mạch:** hiểu rõ câu hỏi nối tiếp về bộ đồ đang ghép (*bộ sưu tập, kiểm tra size M/39, "món thứ 2", "món vừa đổi", so sánh chọn món, tổng giá*).
- **Hybrid RAG tốc độ cao:** kết hợp `BM25 + SQLite FTS5 + BAAI/bge-m3 + Weighted RRF` (`P50 = 11,9 ms`).
- **Bảo mật 3 lớp:** kháng Prompt Injection (`100%` trên 50 ca tấn công), ẩn hoàn toàn thông tin mô hình và khóa nội bộ khỏi giao diện khách hàng.
- **Trải nghiệm tinh gọn, mượt mà:** kéo thả xem trước mờ → chọn size/màu → sáng lên, ô nhập chat tự giãn và hiển thị tin nhắn tức thì.

---

## Kết quả chính

| Chỉ số đánh giá | Prototype v1 | Agent v2 (Hybrid RRF) |
|---|---:|---:|
| **Retrieval `Recall@10`** (`200` truy vấn) | `86,0%` | **`100,0%`** |
| **Single-turn Grounding & Budget** (`100` ca) | `100,0%` | **`100,0%`** |
| **Multi-turn Budget** (`60` hội thoại / `122` lượt) | `99,18%` | **`100,0%`** |
| **Prompt Injection Defense** (`50` ca) | `60,0%` | **`100,0%`** |

---

## Hình ảnh kết quả thực tế

### Giao diện chính AI Stylist Studio
![Giao diện chính Aethelgard AI Stylist Studio](docs/images/ui_starter_collection.png)

### Kéo thả phối đồ & Hoàn thiện bộ trang phục
| Kéo thả xem trước mờ & chọn size/màu | Cập nhật bộ đồ & tính tổng tiền tức thì |
|---|---|
| ![Kéo thả sản phẩm vào bộ đồ](docs/images/ui_drag_drop_pending.png) | ![Hoàn thiện bộ đồ và tính tổng tiền chính xác](docs/images/ui_followup_total_budget.png) |

### Tra cứu bộ sưu tập & Tồn kho thật theo biến thể
| Thông tin bộ sưu tập tức thì | Kiểm tra tồn kho size M thật |
|---|---|
| ![Hỏi bộ sưu tập của sản phẩm](docs/images/ui_collection_info.png) | ![Kiểm tra size M chính xác](docs/images/ui_check_stock_size.png) |

### Gợi ý đa danh mục & Theo dịp mặc
| Túi xách & áo blazer dự tiệc sang trọng | Phụ kiện tinh tế phối cùng `Guidi Boots` |
|---|---|
| ![Gợi ý túi Innerraum và blazer Rier dự tiệc](docs/images/ui_multicat_after_fix.png) | ![Gợi ý phụ kiện ví da và cà vạt lụa](docs/images/ui_accessories_guidi.png) |

| Gợi ý giày dép đồng điệu màu sắc | Tư vấn dịp tiệc cưới ngoài trời |
|---|---|
| ![Gợi ý giày dép phối đồ](docs/images/ui_shoes_suggestion.png) | ![Tư vấn phối đồ dự tiệc cưới ngoài trời](docs/images/ai_stylist_occasion_chat.jpg) |

### Vận hành `vLLM 14B + LoRA` trên Kaggle (`2× Tesla T4`)
![Bảng điều khiển khởi động Kaggle boot.sh serve đạt 5/5 100%](docs/images/kaggle_serve_dashboard.png)

---

## Cấu trúc dự án

```text
ai-stylist/
├── boot.sh                    # Entrypoint 1 lệnh trên Kaggle
├── core/                      # Catalog SQLite, biến thể, ghép bộ sưu tập & hồ sơ cơ thể
├── retrieval/                 # Hybrid RAG (BM25 + FTS5 + BGE-M3 + RRF)
├── agent/                     # StylistAgentV2 (Fast/Tool Path, Memory, Guardrail)
├── data_engine/               # Làm giàu dữ liệu & chưng cất từ Teacher 32B
├── training/                  # Huấn luyện 2 giai đoạn rsLoRA SFT -> DPO/RPO
├── serving/                   # Serve UI, Cloud Bridge, FastAPI (:8000) & Web độc lập
├── eval/                      # Bộ kiểm thử & báo cáo định lượng
└── docs/
    ├── BAO_CAO.md             # Báo cáo kỹ thuật đầy đủ
    └── images/                # Ảnh chụp giao diện & kết quả
```

---

## Khởi chạy nhanh

### 1. Chạy Mức 2 trên Kaggle (`GPU T4 × 2`, bật `Internet`)
```bash
!export STYLIST_LLM_API_KEY="<your-secret-key>" && curl -fsSL https://raw.githubusercontent.com/ducmanh-jr/AI_styles/main/boot.sh | sh -s -- serve
```
*(Các chế độ khác: `distill` · `sft` · `dpo` · `train` · `backup` · `eval` · `serve`)*

### 2. Chạy AI Stylist Studio trên máy cá nhân
```bash
pip install -r serving/requirements.txt
python serving/stylist_api.py --host 127.0.0.1 --port 8000
```
- **AI Stylist Studio:** `http://localhost:8000/`
- **Kết nối Cloud (ẩn):** `http://localhost:8000/cloud`

---

## Tài liệu chi tiết
Xem toàn bộ phân tích kiến trúc, toán học RRF, quy trình chưng cất/huấn luyện `32B → 14B`, bảo mật, bảng số liệu và nhật ký tối ưu tại **[docs/BAO_CAO.md](docs/BAO_CAO.md)**.
