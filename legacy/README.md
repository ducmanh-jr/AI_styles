# Legacy v1 Prototypes

Thư mục này lưu giữ các script thử nghiệm thế hệ đầu (v1) phục vụ đối chiếu lịch sử nghiên cứu. Không dùng cho pipeline hiện tại:

- `build_dataset.py` — Đã được thay thế bởi `data_engine/build_sft_dpo_dataset.py` và `data_engine/teacher_distill.py` (loại bỏ rò rỉ dữ liệu eval và sụp đổ đa dạng sản phẩm).
- `eval_stylist.py` — Đã được thay thế bởi bộ benchmark đầy đủ `eval/run_benchmark.py`.
- `kaggle_train_and_serve.py` — Đã được thay thế bởi `training/train_14b_t4x2.py` và `serving/kaggle_master_pipeline.py`.
