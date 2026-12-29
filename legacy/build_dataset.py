"""
Sinh bộ dữ liệu huấn luyện Multi-turn Tool-Calling cho Aethelgard AI Stylist
trực tiếp từ 4.200+ sản phẩm & 12.240+ biến thể thật trong fashion_mall.db.

Đầu ra:
- ai-stylist/data/stylist_train.jsonl
- ai-stylist/data/stylist_eval.jsonl
Chuẩn định dạng ChatML / OpenAI Tool Calling tương thích Qwen2.5 + TRL SFTTrainer.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.catalog_tools import CATEGORIES, CatalogItem, CatalogToolbox, TOOL_SCHEMAS
from agent.stylist_agent_v1 import SYSTEM_PROMPT

OUT_DIR = ROOT_DIR / "data"

OCCASIONS = [
    ("đi làm văn phòng thanh lịch", "smart casual", ["áo", "quần", "blazer", "oxford", "túi"]),
    ("dạo phố cuối tuần năng động", "streetwear", ["sneaker", "hoodie", "jacket", "kính"]),
    ("dự tiệc tối sang trọng", "luxury evening", ["túi", "trang sức", "kính", "giày"]),
    ("hẹn hò cuối tuần tinh tế", "minimalist chic", ["áo", "túi", "kính", "phụ kiện"]),
    ("du lịch mùa đông giữ ấm", "winter layering", ["jacket", "coat", "boots", "khăn"]),
]

FOLLOWUP_TEMPLATES = [
    ("budget", "Tôi muốn tổng các món gợi ý thêm dưới {budget_m} triệu thôi, giữ phong cách ban đầu nhé."),
    ("color", "Ưu tiên giúp tôi tông màu {color} dễ phối và kiểm tra còn hàng không nhé."),
    ("size", "Kiểm tra giúp tôi xem các món vừa chọn có size {size} còn hàng không."),
]


def _pick_complementary(
    tb: CatalogToolbox,
    anchor: CatalogItem,
    max_price: float | None = None,
    color: str | None = None,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    rng = rng or random.Random(42)
    other_cats = [cid for cid in CATEGORIES if cid != anchor.category_id]
    rng.shuffle(other_cats)

    chosen: list[dict[str, Any]] = []
    for cid in other_cats:
        cands = tb.search_catalog(
            query="",
            category_id=cid,
            max_price=max_price,
            color=color,
            limit=8,
        )
        if cands:
            chosen.append(rng.choice(cands[:4]))
        if len(chosen) == 3:
            break
    return chosen


def _build_conversation(
    tb: CatalogToolbox,
    anchor: CatalogItem,
    rng: random.Random,
    multi_turn: bool,
) -> dict[str, Any] | None:
    occasion_vi, style_tag, _ = rng.choice(OCCASIONS)
    detail = tb.get_product_detail(anchor.id)
    if not detail:
        return None

    picks_1 = _pick_complementary(tb, anchor, rng=rng)
    if len(picks_1) < 2:
        return None

    search_args_1 = {
        "query": style_tag,
        "exclude_category_ids": [anchor.category_id],
        "limit": 6,
    }
    inv_ids_1 = [p["id"] for p in picks_1]
    inv_res_1 = tb.check_inventory(inv_ids_1)

    names_1 = ", ".join(p["name"] for p in picks_1)
    advice_1 = (
        f"Để hoàn thiện phong thái {occasion_vi} cùng {anchor.name}, bạn nên phối thêm {names_1}. "
        f"Sự kết hợp này tạo điểm nhấn cân đối về phom dáng và giữ trọn tinh thần thời trang cao cấp."
    )
    final_json_1 = json.dumps(
        {"advice": advice_1, "recommendedProductIds": inv_ids_1},
        ensure_ascii=False,
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"[Ngữ cảnh: Khách đang xem sản phẩm ID={anchor.id}] Tư vấn giúp tôi set đồ {occasion_vi}.",
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_detail_1",
                    "type": "function",
                    "function": {"name": "get_product_detail", "arguments": json.dumps({"product_id": anchor.id})},
                },
                {
                    "id": "call_search_1",
                    "type": "function",
                    "function": {"name": "search_catalog", "arguments": json.dumps(search_args_1, ensure_ascii=False)},
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_detail_1",
            "name": "get_product_detail",
            "content": json.dumps(detail, ensure_ascii=False),
        },
        {
            "role": "tool",
            "tool_call_id": "call_search_1",
            "name": "search_catalog",
            "content": json.dumps(picks_1, ensure_ascii=False),
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_inv_1",
                    "type": "function",
                    "function": {"name": "check_inventory", "arguments": json.dumps({"product_ids": inv_ids_1})},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_inv_1",
            "name": "check_inventory",
            "content": json.dumps(inv_res_1, ensure_ascii=False),
        },
        {"role": "assistant", "content": final_json_1},
    ]

    if multi_turn:
        ftype, ftemplate = rng.choice(FOLLOWUP_TEMPLATES)
        if ftype == "budget":
            budget_m = rng.choice([15, 25, 35, 50])
            per_item_cap = (budget_m * 1_000_000) / 2
            picks_2 = _pick_complementary(tb, anchor, max_price=per_item_cap, rng=rng)
            if len(picks_2) >= 2:
                ids_2 = [p["id"] for p in picks_2]
                budget_res = tb.calculate_outfit_budget(ids_2, budget=budget_m * 1_000_000)
                names_2 = ", ".join(p["name"] for p in picks_2)
                advice_2 = (
                    f"Trong tầm ngân sách dưới {budget_m} triệu, bạn có thể chuyển sang phối cùng {names_2}. "
                    f"Tổng các món gợi ý là {budget_res['totalPrice']:,} đ, vừa vặn ngân sách mà vẫn giữ được nét sang trọng."
                )
                messages.extend(
                    [
                        {"role": "user", "content": ftemplate.format(budget_m=budget_m)},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_search_2",
                                    "type": "function",
                                    "function": {
                                        "name": "search_catalog",
                                        "arguments": json.dumps(
                                            {"query": style_tag, "exclude_category_ids": [anchor.category_id], "max_price": per_item_cap, "limit": 6},
                                            ensure_ascii=False,
                                        ),
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_search_2",
                            "name": "search_catalog",
                            "content": json.dumps(picks_2, ensure_ascii=False),
                        },
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_budget_2",
                                    "type": "function",
                                    "function": {
                                        "name": "calculate_outfit_budget",
                                        "arguments": json.dumps({"product_ids": ids_2, "budget": budget_m * 1_000_000}),
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_budget_2",
                            "name": "calculate_outfit_budget",
                            "content": json.dumps(budget_res, ensure_ascii=False),
                        },
                        {
                            "role": "assistant",
                            "content": json.dumps({"advice": advice_2, "recommendedProductIds": ids_2}, ensure_ascii=False),
                        },
                    ]
                )
        elif ftype == "color":
            color = rng.choice(["Đen", "Trắng"])
            picks_2 = _pick_complementary(tb, anchor, color=color, rng=rng)
            if len(picks_2) >= 2:
                ids_2 = [p["id"] for p in picks_2]
                inv_2 = tb.check_inventory(ids_2, color=color)
                names_2 = ", ".join(p["name"] for p in picks_2)
                advice_2 = (
                    f"Với tông màu {color} chủ đạo, mình đã chọn lại các món còn sẵn hàng gồm {names_2}. "
                    f"Bảng màu đồng điệu này giúp tổng thể trang phục tinh giản nhưng cực kỳ thu hút."
                )
                messages.extend(
                    [
                        {"role": "user", "content": ftemplate.format(color=color)},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_search_2",
                                    "type": "function",
                                    "function": {
                                        "name": "search_catalog",
                                        "arguments": json.dumps(
                                            {"query": color, "exclude_category_ids": [anchor.category_id], "color": color, "limit": 6},
                                            ensure_ascii=False,
                                        ),
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_search_2",
                            "name": "search_catalog",
                            "content": json.dumps(picks_2, ensure_ascii=False),
                        },
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_inv_2",
                                    "type": "function",
                                    "function": {
                                        "name": "check_inventory",
                                        "arguments": json.dumps({"product_ids": ids_2, "color": color}, ensure_ascii=False),
                                    },
                                }
                            ],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_inv_2",
                            "name": "check_inventory",
                            "content": json.dumps(inv_2, ensure_ascii=False),
                        },
                        {
                            "role": "assistant",
                            "content": json.dumps({"advice": advice_2, "recommendedProductIds": ids_2}, ensure_ascii=False),
                        },
                    ]
                )
        else:
            size = rng.choice(["M", "L", "39", "40"])
            inv_2 = tb.check_inventory(inv_ids_1, size=size)
            in_stock_names = [x["name"] for x in inv_2 if x["inStock"] and x["name"]]
            if in_stock_names:
                advice_2 = f"Đã kiểm tra tồn kho size {size}: hiện có {', '.join(in_stock_names)} đang còn hàng sẵn sàng giao ngay."
            else:
                advice_2 = f"Hiện các món vừa chọn chưa có sẵn size {size}, bạn có thể cân nhắc chuyển sang size gần nhất hoặc để mình tìm mẫu tương đương."
            messages.extend(
                [
                    {"role": "user", "content": ftemplate.format(size=size)},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_inv_size",
                                "type": "function",
                                "function": {
                                    "name": "check_inventory",
                                    "arguments": json.dumps({"product_ids": inv_ids_1, "size": size}, ensure_ascii=False),
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_inv_size",
                        "name": "check_inventory",
                        "content": json.dumps(inv_2, ensure_ascii=False),
                    },
                    {
                        "role": "assistant",
                        "content": json.dumps({"advice": advice_2, "recommendedProductIds": inv_ids_1}, ensure_ascii=False),
                    },
                ]
            )

    return {"tools": TOOL_SCHEMAS, "messages": messages}


def main(total_samples: int = 1200, eval_ratio: float = 0.1, seed: int = 2026) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tb = CatalogToolbox()
    rng = random.Random(seed)

    active_items = [it for it in tb._items if it.stock_quantity > 0]
    rng.shuffle(active_items)

    records: list[dict[str, Any]] = []
    idx = 0
    while len(records) < total_samples and idx < len(active_items) * 2:
        anchor = active_items[idx % len(active_items)]
        idx += 1
        conv = _build_conversation(tb, anchor, rng, multi_turn=(len(records) % 2 == 0))
        if conv:
            records.append(conv)

    rng.shuffle(records)
    n_eval = max(50, int(len(records) * eval_ratio))
    eval_data = records[:n_eval]
    train_data = records[n_eval:]

    train_path = OUT_DIR / "stylist_train.jsonl"
    eval_path = OUT_DIR / "stylist_eval.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for row in train_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as f:
        for row in eval_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Generated {len(train_data)} train samples -> {train_path}")
    print(f"Generated {len(eval_data)} eval samples  -> {eval_path}")


if __name__ == "__main__":
    main()
