"""
Script Fine-tune Qwen2.5-14B-Instruct (hoặc 7B) trên Kaggle 2x T4 (32GB VRAM)
bằng QLoRA 4-bit (fp16=True cho kiến trúc Turing T4) + TRL SFTTrainer.

Cách dùng trên Kaggle Notebook (chọn Accelerator: GPU T4 x2):
1. Upload `stylist_train.jsonl` và `stylist_eval.jsonl` vào Kaggle Dataset.
2. Chạy phần `train()` để tạo LoRA adapter tại `/kaggle/working/aethelgard-stylist-lora`.
3. Chạy phần `serve_vllm()` để mở endpoint OpenAI-compatible + tunnel cho `stylist_agent.py` gọi thử.
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct")  # Đổi thành Qwen/Qwen2.5-14B-Instruct nếu muốn bản lớn hơn
TRAIN_FILE = os.getenv("TRAIN_FILE", "/kaggle/input/aethelgard-stylist/stylist_train.jsonl")
EVAL_FILE = os.getenv("EVAL_FILE", "/kaggle/input/aethelgard-stylist/stylist_eval.jsonl")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/kaggle/working/aethelgard-stylist-lora")


def _filter_kwargs(cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(cls.__init__)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        m = {k: v for k, v in msg.items() if v is not None}
        if "tool_calls" in m and isinstance(m["tool_calls"], list):
            m.setdefault("content", "")
            norm_calls = []
            for tc in m["tool_calls"]:
                tc_copy = dict(tc)
                fn = tc_copy.get("function")
                if isinstance(fn, dict):
                    fn_copy = dict(fn)
                    args = fn_copy.get("arguments")
                    if isinstance(args, str):
                        try:
                            fn_copy["arguments"] = json.loads(args)
                        except json.JSONDecodeError:
                            pass
                    tc_copy["function"] = fn_copy
                norm_calls.append(tc_copy)
            m["tool_calls"] = norm_calls
        cleaned.append(m)
    return cleaned


def _load_chat_dataset(path: str, tokenizer: Any) -> Any:
    from datasets import Dataset

    rows: list[dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ex = json.loads(line)
            msgs = _normalize_messages(ex["messages"])
            text = tokenizer.apply_chat_template(
                msgs,
                tools=ex.get("tools") or None,
                tokenize=False,
                add_generation_prompt=False,
            )
            rows.append({"text": text})
    return Dataset.from_list(rows)


def train() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,  # T4 dùng fp16 (không hỗ trợ bf16)
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",  # Tự động chia đều lên 2x T4
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    base_model.config.use_cache = False

    train_ds = _load_chat_dataset(TRAIN_FILE, tokenizer)
    eval_ds = _load_chat_dataset(EVAL_FILE, tokenizer)

    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(base_model, lora_config)
    model.enable_input_require_grads()
    for _name, param in model.named_parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)
        elif not param.requires_grad and param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float16)

    sft_args = SFTConfig(
        **_filter_kwargs(
            SFTConfig,
            {
                "output_dir": OUTPUT_DIR,
                "num_train_epochs": 2,
                "per_device_train_batch_size": 1,
                "per_device_eval_batch_size": 1,
                "gradient_accumulation_steps": 8,
                "learning_rate": 1.5e-4,
                "lr_scheduler_type": "cosine",
                "warmup_ratio": 0.05,
                "optim": "paged_adamw_8bit",
                "fp16": False,  # Tránh ValueError: Attempting to unscale FP16 gradients trên T4
                "bf16": False,
                "prediction_loss_only": True,
                "eval_accumulation_steps": 1,
                "gradient_checkpointing": True,
                "gradient_checkpointing_kwargs": {"use_reentrant": False},
                "logging_steps": 20,
                "eval_strategy": "steps",
                "evaluation_strategy": "steps",
                "eval_steps": 100,
                "save_steps": 100,
                "save_total_limit": 2,
                "max_length": 2048,
                "max_seq_length": 2048,
                "dataset_text_field": "text",
                "report_to": "none",
            },
        )
    )

    trainer = SFTTrainer(
        **_filter_kwargs(
            SFTTrainer,
            {
                "model": model,
                "args": sft_args,
                "train_dataset": train_ds,
                "eval_dataset": eval_ds,
                "processing_class": tokenizer,
                "tokenizer": tokenizer,
                "dataset_text_field": "text",
            },
        )
    )
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved LoRA adapter to {OUTPUT_DIR}")


def print_vllm_serve_command() -> None:
    """In lệnh chạy vLLM trên Kaggle 2x T4 sau khi train xong."""
    cmd = (
        f"python -m vllm.entrypoints.openai.api_server "
        f"--model {BASE_MODEL} "
        f"--dtype float16 "
        f"--tensor-parallel-size 2 "
        f"--max-model-len 4096 "
        f"--enable-auto-tool-choice "
        f"--tool-call-parser hermes "
        f"--enable-lora "
        f"--lora-modules qwen2.5-stylist={OUTPUT_DIR} "
        f"--port 8000"
    )
    print("Chạy lệnh sau trên Kaggle để mở OpenAI-compatible API:")
    print(cmd)
    print("Sau đó mở tunnel: cloudflared tunnel --url http://localhost:8000")


if __name__ == "__main__":
    if Path(TRAIN_FILE).exists():
        train()
    else:
        print(f"Chưa thấy {TRAIN_FILE} (file này chạy trên môi trường Kaggle).")
    print_vllm_serve_command()
