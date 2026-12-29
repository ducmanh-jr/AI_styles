"""
Bộ Eval đo chất lượng AI Stylist Agent theo mục tiêu dự án:
1. JSON hợp lệ & đúng contract OutfitRecommendationResponseDto
2. 100% sản phẩm gợi ý tồn tại trong DB & còn hàng (StockQuantity > 0)
3. Đa dạng danh mục (không trùng danh mục sản phẩm đang xem)
4. Tuân thủ ràng buộc ngân sách (khi khách yêu cầu giá tối đa)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.catalog_tools import CatalogToolbox
from agent.stylist_agent_v1 import StylistAgent

TEST_CASES = [
    {"product_id": 4162, "query": "Phối đồ đi làm văn phòng thanh lịch", "max_price": None},
    {"product_id": 4162, "query": "Dạo phố cuối tuần năng động dưới 20 triệu", "max_price": 20_000_000},
    {"product_id": 10095, "query": "Dự tiệc tối sang trọng", "max_price": None},
    {"product_id": 10610, "query": "Du lịch mùa đông giữ ấm dưới 25 triệu", "max_price": 25_000_000},
]


def run_eval(base_url: str = "", model: str = "qwen2.5-stylist") -> None:
    tb = CatalogToolbox()
    agent = StylistAgent(tb, base_url=base_url or None, model=model)

    passed = 0
    for idx, tc in enumerate(TEST_CASES, start=1):
        res = agent.chat(session_id=f"eval-{idx}", user_query=tc["query"], product_id=tc["product_id"])
        api_obj = res.to_api_dict()
        anchor = tb.get_product_detail(tc["product_id"])
        picks = api_obj["recommendedProducts"]

        all_in_stock = all(
            (d := tb.get_product_detail(p["id"])) is not None and d["stockQuantity"] > 0
            for p in picks
        )
        no_anchor_cat_dup = anchor is None or all(p["categoryId"] != anchor["categoryId"] for p in picks)
        budget_ok = tc["max_price"] is None or all(p["basePrice"] <= tc["max_price"] for p in picks)

        ok = bool(api_obj["recommendation"]) and len(picks) >= 1 and all_in_stock and no_anchor_cat_dup and budget_ok
        if ok:
            passed += 1

        print(
            f"[Case {idx}] ok={ok} | picks={len(picks)} | inStock={all_in_stock} | "
            f"diffCat={no_anchor_cat_dup} | budgetOk={budget_ok} | tools={len(res.tool_trace)}"
        )

    print(f"\nTổng kết Eval: {passed}/{len(TEST_CASES)} ca đạt chuẩn.")


if __name__ == "__main__":
    run_eval()
