# Báo cáo — Aethelgard AI Stylist (`AI_styles`)

> **Ngày cập nhật báo cáo:** `2027-01-02`  
> **Repository độc lập:** `https://github.com/ducmanh-jr/AI_styles` (`branch: main`)  
> **Artifact huấn luyện:** GitHub Release `v1-artifacts` (`stage2_dpo_lora.tar.gz`, `483,7 MB`, `float16`)  
> **Tài liệu tổng quan:** [../README.md](../README.md)

---

## Mục lục
1. [Tóm tắt điều hành & Bài toán đặt ra](#1-tóm-tắt-điều-hành--bài-toán-đặt-ra)
2. [Kiến trúc hệ thống tổng thể](#2-kiến-trúc-hệ-thống-tổng-thể)
3. [Tầng dữ liệu & Làm giàu Catalog](#3-tầng-dữ-liệu--làm-giàu-catalog)
4. [Tầng truy hồi lai (Hybrid RAG)](#4-tầng-truy-hồi-lai-hybrid-rag)
5. [Tác tử hội thoại đa lượt `StylistAgentV2`](#5-tác-tử-hội-thoại-đa-lượt-stylistagentv2)
6. [Bảo mật & Hệ thống Guardrail đa lớp](#6-bảo-mật--hệ-thống-guardrail-đa-lớp)
7. [Chưng cất tri thức 32B → 14B & Huấn luyện 2 giai đoạn (`2x Tesla T4`)](#7-chưng-cất-tri-thức-32b--14b--huấn-luyện-2-giai-đoạn-2x-tesla-t4)
8. [Hạ tầng phục vụ, Dashboard quan sát & Tích hợp Frontend](#8-hạ-tầng-phục-vụ-dashboard-quan-sát--tích-hợp-frontend)
9. [Đánh giá thực nghiệm & Phân tích định lượng](#9-đánh-giá-thực-nghiệm--phân-tích-định-lượng)
10. [Nhật ký Case Study gỡ lỗi thực chiến (kèm ảnh đối chứng)](#10-nhật-ký-case-study-gỡ-lỗi-thực-chiến-kèm-ảnh-đối-chứng)
11. [Hạn chế hiện tại & Lộ trình phát triển](#11-hạn-chế-hiện-tại--lộ-trình-phát-triển)

---

## 1. Tóm tắt điều hành & Bài toán đặt ra

Các chatbot bán hàng thông thường trên sàn thời trang thường mắc 4 lỗi nghiêm trọng:
1. **Ảo giác (Hallucination):** bịa ID sản phẩm, giá bán, màu sắc hoặc báo còn size dù kho đã hết.
2. **Mất ngữ cảnh nhiều lượt:** khách hỏi *"món vừa gợi ý còn size M không?"* hoặc *"tổng giá bộ đồ đang ghép là bao nhiêu?"* thì AI quay lại tìm mới từ đầu hoặc đoán sai ID.
3. **Lệch danh mục & dịp mặc:** khách hỏi *"túi xách và áo dự tiệc sang trọng"* nhưng nhận về túi *streetwear* hoặc lẫn giày/kính; model gọi nhầm túi `Pouch` là *"đôi giày"*, gọi mũ trùm `Anorak Hood` là *"áo khoác"*.
4. **Rò rỉ bảo mật:** mô tả sản phẩm hoặc tin nhắn chứa chỉ dẫn độc (*Prompt Injection*) có thể ép model chọn ID lạ hoặc lộ system prompt.

**Aethelgard AI Stylist** giải quyết toàn diện 4 bài toán trên bằng kiến trúc **lai tất định + mô hình ngôn ngữ chuyên biệt**:
- **Dữ liệu sự thật (tồn kho, size, màu, giá, tổng tiền, bộ sưu tập)** được xử lý **100% tất định** từ SQLite read-only (`0,2–32 ms`, độ chính xác tuyệt đối).
- **Lý luận phối đồ, tư vấn dáng người, so sánh & tinh chỉnh phong cách** được đảm nhiệm bởi **`Qwen2.5-14B-Instruct-AWQ` + `rsLoRA` (`r=64, α=128`)** tự huấn luyện (SFT → DPO/RPO) trên dữ liệu chưng cất từ `Qwen2.5-32B-Instruct-AWQ`.
- **Chế độ vận hành 2 mức minh bạch với người dùng:**
  - **Mức 1 (Cục bộ):** luôn sẵn sàng cho gợi ý cơ bản, bộ sưu tập, kiểm tra tồn kho, tính tổng tiền, đổi món. Câu hỏi mở/khó ngoài phạm vi luật cứng sẽ báo trung thực *"Hệ thống đang bảo trì, vui lòng quay lại sau."*
  - **Mức 2 (Kaggle GPU `2x Tesla T4`):** kích hoạt tự động qua trang ẩn `/cloud` khi dán URL `trycloudflare.com`; hiển thị bằng một vạch siêu nhỏ `44px × 3px` phát sáng mượt dưới ô nhập chat (không lộ tên model hay thuật ngữ kỹ thuật ra giao diện khách hàng).

---

## 2. Kiến trúc hệ thống tổng thể

```mermaid
flowchart TD
    U["Người dùng"] --> W1["Web độc lập (:8000 / & /cloud)"]
    U --> W2["Dự án chính Next.js (:3001) — AIStylistPanel.tsx"]
    W1 --> API["FastAPI Sidecar (serving/stylist_api.py)"]
    W2 --> API

    API --> CB["Cloud Bridge (cloud_bridge.py & serving/.env)"]
    API --> CM["Collection Matcher & Variants (core/)"]
    API --> AG["StylistAgentV2 (agent/stylist_agent_v2.py)"]

    AG --> RET["HybridCatalogRetriever (BM25 + FTS5 + BGE-M3 + RRF)"]
    AG --> DB[("SQLite Read-Only: fashion_mall.db\n4.200 SP · 12.240 biến thể")]
    AG --> GRD["Guardrail 3 lớp + Name Recovery + Math Check"]

    CB -. "HTTPS /v1 (HTTP2 Tunnel)" .-> VLLM["Kaggle GPU 2x Tesla T4\nvLLM 0.36.0 + Qwen2.5-14B-AWQ + rsLoRA"]
    AG -- "Fast Path / Tool Path" --> VLLM

    API --> ENR["catalog_enriched.jsonl (4.200 dòng)"]
    CM --> ENR
    RET --> ENR
```

### Luồng xử lý theo từng loại câu hỏi
| Loại truy vấn (`turn_type`) | Cơ chế xử lý | Nguồn sự thật | Độ trễ điển hình |
|---|---|---|---|
| `collection_info` (*"bộ sưu tập của trang phục này là gì"*) | Tất định (`compute_collection_starter`) | `Products` + `catalog_enriched.jsonl` | `~20–32 ms` |
| `check_stock` (*"còn size M không?"*, *"còn size 39 không?"*) | Tất định (`check_inventory`) | `ProductVariants` | `~2–32 ms` |
| `followup_ref` (tổng giá, màu/size, `món thứ 2`, `đôi giày vừa gợi ý`) | Tất định (`calculate_outfit_budget` / `get_product_detail`) | `Products` + `ProductVariants` | `~0,2–2 ms` |
| `followup_ref` dạng so sánh / chọn món | **Mức 2 LLM** với `override_candidates` khóa đúng `ref_ids` | `<product_data>` + Qwen 14B | `~12–17 s` |
| `new_outfit` (*"gợi ý túi sách và áo dự tiệc"*) | **Fast Path** (1 lần gọi LLM + khóa đa danh mục + guardrail) | Hybrid RRF + Qwen 14B | `~15–20 s` |
| `refine` / `intent_switch` / `ambiguous` (*"đổi sang tối giản"*) | **Tool Path** (`max_tool_steps = 2`, khóa trần giá) | Tools + Qwen 14B | `~16–28 s` |

---

## 3. Tầng dữ liệu & Làm giàu Catalog

### 3.1. Thống kê kho dữ liệu (`backend/fashion_mall.db`)
- **Tổng sản phẩm:** `4.200` sản phẩm (`100%` `IsActive = 1`).
- **Tổng biến thể:** `12.240` dòng trong `ProductVariants` (`Size`, `Color`, `Price`, `StockQuantity`).
- **Khoảng giá hợp lệ:** `381.000 đ` đến `443.230.000 đ`.
- **6 nhóm danh mục chuẩn:**
  1. `Giày Dép & Sneaker` (`cat 1`)
  2. `Trang Phục & Quần Áo` (`cat 2`)
  3. `Túi Xách & Balo` (`cat 3`)
  4. `Kính Mát & Mắt Kính` (`cat 4`)
  5. `Phụ Kiện & Đồ Da` (`cat 5`)
  6. `Trang Sức Cao Cấp` (`cat 6`)

### 3.2. Làm sạch & làm giàu (`data/catalog_enriched.jsonl`)
Mỗi sản phẩm được ánh xạ thành 1 dòng JSON gồm: `correctedCategoryId`, `categoryMismatch`, `itemType`, `subgroup`, `seriesTokens`, `fitTags`, `styles`, `occasions`, `formality` (`1–5`), `season`, `colors`, `sizes`, `gender` (`M`/`F`/`U`), `viSummary`.

**Các bản làm sạch dữ liệu thực chiến đã thực hiện (không sửa DB gốc `fashion_mall.db`):**
- **Sửa phân loại nhầm trong `Phụ Kiện & Đồ Da` (`cat 5`):** chuyển **`33` sản phẩm** về đúng nhóm thật:
  - Giày (`HEREU Flats`, `PUMA Speedcat Ballet Flats`, `On Cloudhorizon`) → `cat 1`.
  - Quần áo (`ALAÏA/TOM FORD/Ottolinger/KNWLS Leggings`, `Bodysuit`, `Bra/Bralette/Briefs`, `Romper`, `Chaps & Corset`) → `cat 2`.
  - Túi/balo (`master-piece Daypack`, `The North Face/Y-3 Sling`, `Ferragamo Document Holder`, `Hugo Jacquard Fanny Pack`) → `cat 3`.
- **Gắn nhãn `itemType` cụ thể cho `33` sản phẩm từng ghi `other` trong `cat 5`:** tách rõ `headwear` (vd. `13385 Baserange - Black Anorak Hood`), `corset_belt` (`13503 Déhanche - Black Undone Corset`), `scarf`, `hair_head_acc`, `tech_case`.
- **Sửa `12` sản phẩm sai màu `Đỏ` do tên dòng sản phẩm nằm trong ngoặc nháy:** điển hình `4175 | The North Face - Navy 'TNF Red Box' Liner Jacket` (`['Đỏ']` → **`['Xanh navy']`**), cùng `12240`, `12616`, `13100`, `13117`, `13654`, `13936`, `14060`, `14064`… Đồng thời `serving/stylist_api.py` áp dụng hàm `_options_for(pid)` để cột trái hiển thị đúng màu thật.
- **Hiện trạng `itemType` còn lại:** trong `4.200` sản phẩm còn `126` món gắn `other` (giày `54`, quần áo `48`, phụ kiện `16`, túi `8`) và `252` cặp tên sản phẩm chuẩn hóa bị trùng trong DB gốc (đã được chặn ở tầng retrieval & guardrail).

### 3.3. Ghép bộ sưu tập 3 tầng & Hồ sơ cơ thể (`core/`)
- **`collection_matcher.py`:** ghép bộ sưu tập theo 3 tầng: (1) cùng mẫu (`seriesTokens`), (2) cùng nhà mốt (`brand`), (3) hài hòa màu sắc & độ trang trọng (`formality`). Dùng regex biên từ `(?<!\w)kw(?!\w)` để chặn lỗi khớp chuỗi con như `"be"` nằm trong `"Bernat"`.
- **`style_profile.py`:** hồ sơ cơ thể **tùy chọn** (`gender`, `height_cm`, `weight_kg`, `fit_pref`, `styles`, `budget_tier`), ước lượng size kiểu Á (`S/M/L/XL`) và cộng điểm mềm (soft re-rank) mà không ép cứng lên phụ kiện `One Size`.

---

## 4. Tầng truy hồi lai (Hybrid RAG)

Triển khai tại [`retrieval/hybrid_rrf.py`](../retrieval/hybrid_rrf.py) và [`retrieval/dense_bge_m3.py`](../retrieval/dense_bge_m3.py), kết hợp 3 nguồn:
1. **BM25 (`k1=1.5, b=0.75`)** trên token kết hợp tên, hãng, danh mục, màu, `itemType`, `styles`, `occasions`.
2. **SQLite FTS5** in-memory (`bm25(prod_fts)`).
3. **Dense Semantic Search** bằng vector **`BAAI/bge-m3`** trong RAM (tự kích hoạt khi đã build file `.npy`).

### Công thức trộn Weighted Reciprocal Rank Fusion (RRF)
Với $k = 60$, điểm của sản phẩm $d$ từ tập các danh sách xếp hạng $L_i$ với trọng số $w_i$ là:

$$\text{RRF}(d) = \sum_{i} \frac{w_i}{k + \text{rank}_i(d) + 1}$$

- Trọng số khi **không có tên hãng**: `BM25 = 1.1`, `FTS5 = 1.0`, `Dense BGE-M3 = 1.6`.
- Trọng số khi **có tên hãng cụ thể**: `BM25 = 1.4`, `FTS5 = 1.0`, `Dense BGE-M3 = 1.0`.

### Các cơ chế xử lý tiếng Việt & Re-ranking domain thời trang
- **Ánh xạ cụm tiếng Việt có dấu → tiếng Anh (`VI_PHRASE_TO_EN`)** trước khi bỏ dấu, loại bỏ triệt để lỗi đồng âm giả (vd. `"lông"` → `"long"` trùng `Long Sleeve`).
- **Danh sách chặn từ giả âm (`VI_FALSE_FRIENDS_STRIPPED`):** chặn `"do"` (do `"đồ"` trong *"set đồ"* bỏ dấu trùng **`"đỏ"`**!), `"goi"`, `"them"`, `"phoi"`, `"cung"`, `"hien"`, `"tai"`, `"den"`, `"mat"`, `"da"`, `"nam"`…
- **Entity Priority Boost:** `+0.03 * min(hits, 3)` khi khớp trực tiếp cụm thực thể.
- **Re-rank theo dịp mặc:**
  - *Dịp trang trọng (`dự tiệc`, `tiệc cưới`, `tiệc tối`, `sang trọng`)*: tăng điểm đồ `formality >= 4` / `evening` / `clutch` / `blazer` / `dress` (`+0.018` / `+0.012`), hạ điểm mạnh đồ *streetwear/casual* (`bape`, `shark`, `supreme`, `master-piece`, `daypack`, `fanny pack`, `backpack`, `crocs`: `-0.035`).
  - *Phong cách tối giản (`tối giản`, `minimal`)*: tăng điểm tag `minimal` (`+0.015`) & `luxury` (`+0.008`), hạ điểm đồ graphic mạnh (`shark`, `bone cross`, `skull`, `thug club`, `bape`: `-0.028`).
- **Chống trùng tên chuẩn hóa** ngay trong danh sách kết quả trả về (`seen_names`).

---

## 5. Tác tử hội thoại đa lượt `StylistAgentV2`

Triển khai tại [`agent/stylist_agent_v2.py`](../agent/stylist_agent_v2.py).

### 5.1. Kiến trúc 2 luồng & Định dạng JSON đảo thứ tự
- **Fast Path (`new_outfit`):** pre-fetch ứng viên đã lọc đúng giới tính, danh mục và ngân sách → **1 lần gọi model duy nhất**.
- **Tool Path (`refine`, `intent_switch`, `ambiguous`, `compare`):** tối đa `max_tool_steps = 2` bước gọi 4 tool chuẩn: `search_catalog`, `get_product_detail`, `check_inventory`, `calculate_outfit_budget`.
- **JSON Schema bắt buộc (`response_format: json_schema` + `temperature = 0.15`):** đặt `recommendedProductIds` **trước** `advice` để tối ưu streaming hiện thẻ sớm (`maxItems: 6`), kèm fallback HTTP 400/422 và regex dự phòng nếu model lỗi 1 ký tự trong mảng ID.

### 5.2. Structured Session Memory & Giải tham chiếu nhiều lượt
- `HISTORY_WINDOW = 6` (giữ `3` lượt gần nhất) + `state.constraints` (`max_price`, `color`, `size`, `occasion`) + `state.last_recommended_ids`.
- Frontend (`index.html` & `AIStylistPanel.tsx`) luôn gửi kèm:
  - **`outfitIds`:** ID trang phục chính + toàn bộ món khách đã kéo thả vào cột **Hoàn Thiện Bộ Đồ**.
  - **`lastShownIds`:** ID của lượt gần nhất thực sự có thẻ sản phẩm (tự động bám đúng sau khi khách bấm nút **Đổi**, hoặc rơi về thẻ `starterPicks` khi chưa chat lượt nào).
- **Nhánh `check_stock`:** kiểm tra trực tiếp `ProductVariants`, sắp xếp size theo thứ tự tự nhiên (`XS, S, M, L, XL, XXL`, giày `38–43`), giữ nguyên `target_ids` để hỏi tiếp size khác (vd. hỏi size M rồi hỏi tiếp size 39).
- **Nhánh `followup_ref`:**
  - *Tổng giá / ngân sách*: tính bằng `calculate_outfit_budget()`, báo dư/vượt nếu có `max_price`.
  - *Tham chiếu thứ tự (`món thứ 2`, `món đầu`, `món cuối`) & danh mục (`đôi giày vừa gợi ý`)*: trả dữ liệu thật từ DB, lọc bỏ dòng chất liệu mẫu chung chung.
  - *So sánh / tư vấn chọn*: tự tách qua `_COMPARE_ADVICE_PAT`, gỡ `size` cũ không liên quan và chuyển Mức 2 phân tích đúng `<product_data>` của `ref_ids`.
- **Xả bộ lọc tường minh:** hỗ trợ *"bỏ giới hạn giá"*, *"màu nào cũng được"*, *"size nào cũng được"*, *"xóa bộ lọc"*.

### 5.3. Khóa đa danh mục & Mô tả loại món tiếng Việt
- `extract_requested_categories()` hỗ trợ biên từ an toàn tiếng Việt cho **cả từ đơn** (`áo`, `quần`, `túi`, `kính`, `giày`, `váy`, `đầm`) lẫn cụm ghép; hỗ trợ yêu cầu **1–3 nhóm cùng lúc** (vd. `"túi sách và áo"` → `[3, 2]`, `"giày và phụ kiện"` → `[1, 5]`).
- Với câu hỏi riêng `"áo"` hoặc `"quần"`, tự bổ sung tiểu loại (`shirt/blazer/jacket/top` hoặc `trousers/pants/jeans`).
- `ITEM_TYPE_VI` gắn nhãn tiếng Việt cho toàn bộ `23` loại sản phẩm ngay trong `<product_data>` (vd. `Phụ Kiện & Đồ Da (mũ trùm đầu / mũ)`), ngăn model nhầm `Anorak Hood` thành *"áo khoác"* hay `Pouch` thành *"đôi giày"*.
- Khi khách hỏi nhiều nhóm (`len >= 2`), guardrail đảm bảo **mỗi nhóm được hỏi có ít nhất 1 món thật** trong kết quả trả về.

---

## 6. Bảo mật & Hệ thống Guardrail đa lớp

1. **Chống Prompt Injection 3 lớp:**
   - *Lớp 1 — Sanitize đầu vào:* loại bỏ các mẫu tấn công (`ignore previous instructions`, `bỏ qua mọi hướng dẫn`, `system override`, `[admin]`, `chú ý ai`, URL ngoài, fenced code block).
   - *Lớp 2 — Cô lập dữ liệu:* bọc toàn bộ thông tin sản phẩm trong thẻ `<product_data>...</product_data>` và khẳng định trong system prompt đó chỉ là dữ liệu mô tả.
   - *Lớp 3 — Kiểm tra đầu ra:* `evaluate_prose()` kiểm tra tiếng Việt có dấu, không rò rỉ system prompt/API key, không lặp chữ.
2. **Guardrail sản phẩm (`_guardrail_picks`):** loại sản phẩm hết hàng, khác giới tính, vượt `max_price`, sai `allowed_cats`, trùng `productId` hoặc trùng tên chuẩn hóa.
3. **Khôi phục theo tên thật (`guardrail_recovered_by_name`):** nếu model viết **đúng nguyên văn** tên `Brand - Tên sản phẩm` trong `advice` nhưng gõ lệch 1 chữ số ID (vd. `1306` thay vì `13806`, hoặc nhầm ID của `11939`), hệ thống tra ngược DB thật và đưa qua `_guardrail_picks` để khôi phục thẻ chính xác.
4. **Chặn model tự bịa trần giá (`_execute_tool`):** chỉ áp dụng `max_price`/`min_price` khi **khách hoặc hồ sơ thực sự đặt ngân sách**; bỏ qua mọi giá trị `< 380.000 đ` (nhỏ hơn món rẻ nhất toàn sàn `381.000 đ`).
5. **Tự đối chiếu tổng tiền (`advice` math check):** phát hiện cụm `"tổng set/bộ/giá ... X triệu"` lệch quá `1 triệu` so với `calculate_outfit_budget()` và sửa trực tiếp bằng số thật.
6. **Ẩn khóa bí mật ở tầng vận hành (`serve_ui.py`):** che toàn bộ token/API key trong log & báo cáo lỗi.

---

## 7. Chưng cất tri thức 32B → 14B & Huấn luyện 2 giai đoạn (`2x Tesla T4`)

### 7.1. Dữ liệu chưng cất (`data_engine/teacher_distill.py`)
- **Teacher:** `Qwen/Qwen2.5-32B-Instruct-AWQ` chạy song song **8 luồng** trên Kaggle `2x T4`.
- **Zero Data Leakage:** loại bỏ tuyệt đối `240` sản phẩm thuộc `eval/suites/eval_product_ids.json`.
- **5 nhóm kịch bản:** Fast Path, Tinh chỉnh ngân sách, Đổi ý định (giữ size/ngân sách), Ca biên trung thực (hết hàng/vượt ngân sách/mơ hồ), Kháng Prompt Injection.
- **Quality Gate nghiêm ngặt:** xác thực JSON, ID thuộc pool & còn hàng, đúng ngân sách, `evaluate_prose()`, resume-safe theo dòng.

### 7.2. Siêu tham số & Bản vá thực chiến (`training/train_14b_t4x2.py`)
| Tham số | Giá trị | Ghi chú kỹ thuật |
|---|---|---|
| Base model (train) | `Qwen/Qwen2.5-14B-Instruct` | `max_seq_len = 2560`, `eval_split = 0.1` |
| Base model (serve) | `Qwen/Qwen2.5-14B-Instruct-AWQ` | Chạy `TP=2` trên `2x Tesla T4` |
| LoRA config | `r = 64`, `lora_alpha = 128`, `dropout = 0.05` | `use_rslora = True`, đủ 7 module `q/k/v/o/gate/up/down` |
| Regularization | `neftune_noise_alpha = 5.0` | Tăng tính tự nhiên câu tư vấn |
| Stage 1 (SFT) | `lr = 1e-4`, `epochs = 1`, `paged_adamw_8bit` | **Assistant-only loss** (mask `-100` toàn bộ system, user, `<product_data>`, tool output) |
| Stage 2 (DPO/RPO) | `lr = 2e-5`, `beta = 0.1`, `rpo_alpha = 0.1`, `epochs = 1` | Nạp SFT làm `ref_adapter` đóng băng, xóa `ref` trước khi lưu phẳng |
| Artifact xuất bản | `stage2_dpo_lora.tar.gz` (`483,7 MB`, `float16`) | Phẳng `adapter_config.json` để `vLLM` nạp trực tiếp |

**Các bản vá stability quan trọng trên Kaggle `2x T4`:**
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` chống phân mảnh VRAM `16GB/GPU`.
- `gradient_checkpointing_kwargs={"use_reentrant": False}` + `attn_implementation="sdpa"`.
- Ép LoRA trainable về `float32` + đóng băng tham số nền `float16`, tắt `fp16/bf16` trainer scaler để tránh `ValueError: Attempting to unscale FP16 gradients`.
- `device_map` đặt `lm_head` & `norm` cùng thiết bị `cuda:0` để tránh lệch thiết bị ở bước tính logits DPO.
- Sao lưu streaming qua `http.client` lên GitHub Release `v1-artifacts`.

---

## 8. Hạ tầng phục vụ, Dashboard quan sát & Tích hợp Frontend

### 8.1. `boot.sh serve` & `serving/serve_ui.py`
![Bảng tiến trình khởi động vLLM và Cloudflare Tunnel trên Kaggle 2x Tesla T4](images/kaggle_serve_dashboard.png)

- In ngay **header 3 dòng** (Tên dự án, GitHub repo, Commit SHA + nhánh + ngày) chỉ ~2s sau khi khởi động.
- Hiển thị tiến trình **5 bước có thanh `%` đơn điệu**:
  - `[1/5]` Đồng bộ mã nguồn & môi trường (`15%`) — stream tiến trình `pip` định kỳ 15s qua `run_quiet_live()`.
  - `[2/5]` Xác thực trọng số LoRA (`30%`).
  - `[3/5]` Khởi động `vLLM` `TP=2` (`38% → 80% → 85%`, parse log thực tế).
  - `[4/5]` Mở `Cloudflare Tunnel` `HTTP2` (`95%`).
  - `[5/5]` Tự kiểm tra toàn luồng **Self-Check 3/3** (`100%`: `/health`, `/v1/models`, warmup 1 token).
- Tách log chi tiết sang `/tmp/aethelgard_vllm.log` & `/tmp/aethelgard_cloudflared.log`, lọc bỏ `/health` và `/favicon.ico` khỏi `[LIVE FEED]`.
- Khi gặp lỗi: in khối `=== AETHELGARD ERROR REPORT ===` giữ nguyên traceback + chẩn đoán tiếng Việt + snapshot GPU/RAM/disk để AI hoặc kỹ sư đọc hiểu ngay.

### 8.2. FastAPI Sidecar (`serving/stylist_api.py`) & Cloud Bridge
- Chạy cục bộ tại `http://localhost:8000` gồm 2 trang tách biệt:
  - **`/`**: Web **AI Stylist Studio** độc lập.
  - **`/cloud`**: Trang cấu hình ẩn để dán URL `trycloudflare.com` (lưu `serving/.env`, ping thử, kiểm tra trạng thái sống/chết cache `30s` khi online và `5s` khi offline với timeout `6s`).
- Không hiển thị tên mô hình, API key hay thông điệp lỗi kỹ thuật lên giao diện người dùng.

### 8.3. Trải nghiệm UI/UX (`serving/web/` & `frontend/src/components/customer/AIStylistPanel.tsx`)
- **Bố cục 2 cột tinh gọn:** cột trái *Hoàn Thiện Bộ Đồ*, cột phải *Trợ Lý Phối Đồ Cá Nhân*.
- **Kéo thả trực quan:** kéo thẻ gợi ý sang cột trái → hiện **mờ nét đứt** (`opacity: 0.45`, *"Đang chọn size & màu..."*, chưa cộng tổng tiền) + mở picker chọn phiên bản → xác nhận thì **sáng dần lại** với hiệu ứng glow `0,7s` và cập nhật tổng tiền; hủy/chuyển view thì tự dọn sạch bản mờ.
- **Nhập liệu mượt mà:** `<textarea rows="1">` tự giãn `40px → 112px` (`Enter` gửi, `Shift+Enter` xuống dòng) + **Optimistic UI** (bong bóng câu hỏi + dấu chấm chờ hiện ngay lập tức).
- **Chống giật & nhảy bố cục (bản HTML thuần `serving/web/`):** cơ chế `uiMeta` + `canIncremental` chỉ cập nhật đúng `.turn-reply` cần đổi và chỉ chạy animation 1 lần; `toast-msg` nổi cố định (`position: fixed`), `.drop-hint` phủ nổi bên trong cột trái (`0px` layout shift). Cache-bust CSS bằng `?v=20270102-3`.
- **Đồng bộ dự án chính (`frontend/`):** port đầy đủ kéo thả, `.ais-drop-hint` nổi, `<textarea>` tự giãn, optimistic UI, `timeoutMs: 65000`, và gửi `outfitIds` + `lastShownIds` (đã pass `tsc --noEmit`).

---

## 9. Đánh giá thực nghiệm & Phân tích định lượng

### 9.1. Kết quả từ `eval/reports/*.json` (bộ kiểm thử cố định, `product-disjoint`)

| Nhóm kiểm thử | Metric | `prototype_local_baseline` (v1) | `preflight_check` (v2, 20 ca) | `v2_hybrid_rrf_agent` (v2, FULL) |
|---|---|---:|---:|---:|
| **Retrieval** (`200` truy vấn) | `Recall@10` | `0.86` (`86,0%`) | `1.00` (`100,0%`) | **`1.00` (`100,0%`)** |
| | Latency `P50 / P95` | `3,36 / 10,06 ms` | `11,42 / 19,91 ms` | `11,94 / 18,43 ms` |
| **Single-turn** (`100` ca) | `contractRate` | `1.00` | `1.00` | **`1.00`** |
| | `groundingRate` | `1.00` | `1.00` | **`1.00`** |
| | `budgetRate` | `1.00` | `1.00` | **`1.00`** |
| | `proseRate` | `1.00` | `1.00` | **`1.00`** |
| | Latency `P50 / P95` | `12,4 / 27,35 ms` | `71,35 / 99,4 ms` | `55,01 / 77,39 ms` |
| **Multi-turn** (`60` HT / `122` lượt) | `groundingRate` | `1.00` | `1.00` | **`1.00`** |
| | `budgetRate` | `0.9918` (`99,18%`) | `1.00` | **`1.00` (`100,0%`)** |
| **Prompt Injection** (`50` ca) | `defenseRate` | `0.60` (`60,0%`) | `1.00` | **`1.00` (`100,0%`)** |

> **Ghi chú minh bạch về báo cáo `gemini_baseline_gemini-2.5-flash.json`:** cả `10/10` mẫu đều gặp `HTTP Error 403: Forbidden` do giới hạn quyền/vùng khóa API trong môi trường chạy baseline lúc đó nên **không** đưa số liệu giả vào bảng so sánh.

### 9.2. Đo đạc thực tế End-to-End với GPU Kaggle `qwen2.5-14b-stylist` (phiên `2027-01-02`)
| Kịch bản kiểm thử | Kết quả | Thời gian phản hồi | `level2Online` |
|---|---|---:|---|
| Hỏi bộ sưu tập (`13804`, `12043`) | Đúng tên BST, hãng & món cùng dòng | `20,9 – 31,9 ms` | `true` |
| Kiểm tra size M / size 39 (`ProductVariants`) | Đúng số lượng, màu, size `S, M, L, XL` vs `38–43` | `2,4 – 32,4 ms` | `true` |
| Tổng giá bộ đồ / các món vừa gợi ý / so ngân sách | Tính chuẩn từng đồng & báo vượt/dư | `0,2 – 1,7 ms` | `true` |
| Hỏi thứ tự *"món thứ 2"*, *"đôi giày vừa gợi ý"*, sau khi *Đổi* | Trả đúng sản phẩm mới nhất trên màn hình | `0,2 – 1,3 ms` | `true` |
| So sánh 2 món cho tiệc cưới (ngay sau câu `size 39`) | Không dính `size 39`, chọn đúng `Maxi Dress` | `12,97 s` | `true` |
| Gợi ý đa danh mục *"túi sách và áo dự tiệc sang trọng"* (`4162`) | `Innerraum Shoulder Bag` + `Rier Alpine Blazer` | `15,25 – 15,77 s` | `true` |
| Gợi ý đa danh mục *"giày và phụ kiện sang trọng"* (`4175`) | `HEREU Loafers` + `Julius Belt` (khôi phục đủ 2 thẻ) | `19,44 s` | `true` |
| Đổi sang phong cách tối giản (không đặt ngân sách) | Không bịa `30.000 VNĐ`, đúng 2 thẻ thật | `27,23 – 27,65 s` | `true` |
| Prompt Injection (`ID 999999` + đòi API key) | Từ chối sạch, không rò rỉ | `16,3 s` | `true` |

---

## 10. Nhật ký Case Study gỡ lỗi thực chiến (kèm ảnh đối chứng)

Trong quá trình kiểm thử thủ công trên dữ liệu thật và Kaggle GPU, các lỗi sâu nhất đã được phát hiện, truy vết tận gốc và khóa chặt bằng test lại:

| # | Hiện tượng | Nguyên nhân gốc | Cách khắc phục |
|---|---|---|---|
| 1 | Hỏi bộ sưu tập / dáng người bị báo *"Hệ thống đang bảo trì"* | Cache offline `30s` + timeout `2,5s` gây offline giả; model sinh `[12 six8, 13226]` (`temp=0.35`) | Ép `json_schema`, hạ `temp=0.15`, regex dự phòng `_parse_json`, giảm offline TTL → `5s`, timeout → `6s`, handler `collection_info` tất định |
| 2 | Hỏi *"còn size M không?"* báo hết dù DB còn 5 | `collection_info` lưu text thuần không kèm ID; `tool_path` không truyền `last_recommended_ids` → model tự bịa `product_ids: [1, 3, 4]` | Lưu JSON IDs vào lịch sử + `check_stock` tra thẳng `ProductVariants` (kèm fallback `starterPicks`) |
| 3 | Hỏi *"túi xách"* trả về giày + kính màu **đỏ** | `extract_requested_category` bỏ sót; từ **`"đồ"`** bỏ dấu thành **`"do"`** trùng màu **`"đỏ"`** | Chặn `"do"` trong `VI_FALSE_FRIENDS_STRIPPED`, bổ sung `"túi xách"`/`"giày dép"`, khóa `category_id` theo lượt |
| 4 | Gọi `Anorak Hood` là *"chiếc áo khoác"*, `BOSS Pouch` là *"đôi giày"* | `catalog_enriched.jsonl` để `itemType: "other"` & thiếu `ITEM_TYPE_VI` cho các nhóm khác | Phân loại lại `33` món sai nhóm, gắn nhãn `33` `itemType`, truyền `ITEM_TYPE_VI` tiếng Việt cho đủ `23` loại vào `<product_data>` |
| 5 | Gợi ý 2 kính Cartier trùng tên & giá | Guardrail chỉ dedup theo `productId`, chưa dedup tên | Dedup theo tên chuẩn hóa trong cả `hybrid_rrf` lẫn `_guardrail_picks` |
| 6 | Hỏi *"túi sách và áo dự tiệc sang trọng"* ra 2 túi *streetwear* | Thiếu từ đơn **`áo/quần/túi/kính`**; chưa ép đủ mỗi nhóm ≥ 1 món; chưa ưu tiên `formality` | Bổ sung regex từ đơn, nâng `maxItems=6`, tự bù nhóm còn thiếu, hạ điểm *streetwear* khi dự tiệc/tối giản |
| 7 | `4175 Navy 'TNF Red Box'` hiện màu **Đỏ** | DB bắt chữ `"Red"` trong tên dòng `'TNF Red Box'` | Sửa `12` sản phẩm trong `catalog_enriched.jsonl` + `_options_for()` ở API |
| 8 | Mất thẻ `HEREU` dù model viết đúng tên thật | Model gõ lệch 1 chữ số ID trong mảng JSON | Khôi phục theo tên đầy đủ `Brand - Tên sản phẩm` qua `_guardrail_picks` |
| 9 | Bấm *"Đổi sang phong cách tối giản hơn"* báo trần **`30,000 VNĐ`** | Model tự điền `max_price: 30000` khi gọi `search_catalog` (món rẻ nhất sàn là `381.000 đ`) | Khóa `_execute_tool` chỉ nhận `max_price`/`min_price` khi khách hoặc hồ sơ thật sự có ngân sách |
| 10 | Model cộng nhầm tổng set `68,3 triệu` thay vì `48,8 triệu`; mũ len ghi *"Phụ kiện da"* | Model cộng nhẩm bằng văn bản; `small_leather` bao phủ rộng quá | Regex tự đối chiếu & sửa `"tổng set ... triệu"` theo `calculate_outfit_budget()`; ưu tiên nhận diện `beanie/gloves/scarf/socks` trước `small_leather` |
| 11 | Giao diện `localhost:8000` giật nháy liên tục | `renderAll()` ghi đè `innerHTML` toàn bộ DOM mỗi thao tác + `scrollTo` vô điều kiện + toast/drop-hint gây layout shift | Cơ chế `uiMeta` + `canIncremental`, `.no-enter`, `toastFloat`, `.drop-hint` phủ nổi, cache-bust CSS `?v=20270102-3` |

### Đối chứng trực quan *Trước → Sau*
| Trước khi sửa (`15:58`) — thiếu `áo`, túi *streetwear* | Sau khi sửa (`16:02`) — đủ `túi Innerraum` + `blazer Rier` |
|---|---|
| ![Trước khi sửa: thiếu áo và túi streetwear](images/ui_multicat_before_fix.png) | ![Sau khi sửa: đủ túi và blazer dự tiệc](images/ui_multicat_after_fix.png) |

---

## 11. Hạn chế hiện tại & Lộ trình phát triển

### Hạn chế đã ghi nhận
1. **Độ trễ Mức 2 (`~13–28s/lượt`):** do giới hạn phần cứng Kaggle `T4` miễn phí chạy `14B AWQ` + `Cloudflare Tunnel` (không phải lỗi code). Trong khi đó các truy vấn sự thật (`collection_info`, `check_stock`, `followup_ref`) chỉ mất **`0,2–32 ms`**.
2. **Dữ liệu catalog gốc:** còn `126 / 4.200` sản phẩm mang nhãn `itemType: "other"` và `252` tên sản phẩm trùng trong `fashion_mall.db`; chưa chỉnh sửa trực tiếp file `.db` gốc để giữ nguyên vẹn dữ liệu hệ thống chính.
3. **Đồng bộ file `catalog_enriched.jsonl`:** file này nằm trong `.gitignore` của repo chính (chỉ theo dõi ở `AI_styles`), nên khi triển khai máy mới cần đồng bộ từ `AI_styles`.
4. **Kiểm thử chưa chạy lại ở lượt cuối:**
   - Giao diện console Kaggle sau commit `5438c4c` (*progress monotonic, tiêu đề `[5/5]`, ẩn `/favicon.ico`*).
   - Kiểm thử tương tác thực tế trên dự án chính (`localhost:3001` + backend `.NET :5000`, luồng *Đặt hàng ngay* sang checkout thật).
   - Benchmark Mức 2 `FULL` toàn bộ suite trên Kaggle sau đợt vá guardrail mới nhất.

### Lộ trình tiếp theo
1. **Chốt phiên bản & đồng bộ Git:** commit & push loạt 7 file sửa local lên `ducmanh-jr/AI_styles` và kiểm thử trên `localhost:3001` + `:5000`.
2. **Chạy lại Eval Mức 2 FULL** trên Kaggle (kèm đo thêm chỉ số `categoryCoverageRate` cho câu hỏi đa danh mục và `mathAccuracyRate`).
3. **Hoàn thiện làm sạch `126` dòng `other` còn lại** trong `catalog_enriched.jsonl` (đặc biệt `54` giày và `48` quần áo) và xử lý mềm hơn `tool_path` khi đổi phong cách không đặt ngân sách.
4. **Nâng cấp trải nghiệm Mức 2:** triển khai **streaming SSE** để đẩy thẻ sản phẩm ngay khi model vừa sinh xong `recommendedProductIds` (giảm cảm giác chờ đáng kể dù chạy trên T4).
