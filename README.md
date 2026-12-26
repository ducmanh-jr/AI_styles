# Aethelgard AI Stylist (`AI_styles`)

AI Stylist Agent độc lập cho sàn thương mại điện tử thời trang cao cấp **Aethelgard Mall**:
- **Hybrid RAG (BM25 + SQLite FTS5 + `BAAI/bge-m3` + Weighted RRF + Entity Priority Boost)** trên 4.200 sản phẩm & 12.240 biến thể (`Recall@10 = 100%`, `nDCG@10 = 0,9852` trên 60 truy vấn khó).
- **Kiến trúc 2 luồng (Fast Path + Tool Path)** + **Structured Session Memory** (tinh chỉnh ngân sách, thay món, đổi ý định, mơ hồ) + **3 lớp chống Prompt Injection** (`100%` defense).
- **Huấn luyện 2 bước trên Kaggle `GPU T4 x2`:** Teacher Distillation bằng `Qwen/Qwen2.5-32B-Instruct-AWQ` (8 luồng song song) → Student `Qwen/Qwen2.5-14B-Instruct` (`rsLoRA r=64, α=128`, `NEFTune=5.0` → `DPO/RPO rpo_alpha=0.1`).

---

## Chạy 1 dòng duy nhất trên Kaggle (`GPU T4 x2`, bật `Internet`)

### Phiên 1 — Build Vector `BGE-M3` + Chưng cất 1.500 mẫu SFT & DPO (~1–1,5 giờ)
```bash
!curl -fsSL https://raw.githubusercontent.com/ducmanh-jr/AI_styles/main/boot.sh | sh -s -- distill
```

### Phiên 2 — Huấn luyện Vòng 1 (`SFT -> DPO` trên `Qwen2.5-14B-Instruct`, ~5–7 giờ)
```bash
!curl -fsSL https://raw.githubusercontent.com/ducmanh-jr/AI_styles/main/boot.sh | sh -s -- train
```
*(Có thể chạy tách riêng `sft` rồi `dpo` bằng `sh -s -- sft` và `sh -s -- dpo`.)*

### Phục vụ qua `vLLM 14B AWQ + LoRA` + `Cloudflare Tunnel`
```bash
!STYLIST_LLM_API_KEY="your-secret-key" curl -fsSL https://raw.githubusercontent.com/ducmanh-jr/AI_styles/main/boot.sh | sh -s -- serve
```
