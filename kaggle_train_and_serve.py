"""
Script Fine-tune Qwen2.5-14B-Instruct (hoặc 7B) trên Kaggle 2x T4 (32GB VRAM)
bằng QLoRA 4-bit (fp16=True cho kiến trúc Turing T4) + TRL SFTTrainer.

Cách dùng trên Kaggle Notebook (chọn Accelerator: GPU T4 x2):
1. Upload `stylist_train.jsonl` và `stylist_eval.jsonl` vào Kaggle Dataset.
2. Chạy phần `train()` để tạo LoRA adapter tại `/kaggle/working/aethelgard-stylist-lora`.
3. Chạy phần `serve_vllm()` để mở endpoint OpenAI-compatible + tunnel cho `stylist_agent.py` gọi thử.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct")  # Đổi thành Qwen/Qwen2.5-14B-Instruct nếu muốn bản lớn hơn
TRAIN_FILE = os.getenv("TRAIN_FILE", "/kaggle/input/aethelgard-stylist/stylist_train.jsonl")
EVAL_FILE = os.getenv("EVAL_FILE", "/kaggle/input/aethelgard-stylist/stylist_eval.jsonl")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/kaggle/working/aethelgard-stylist-lora")


def train() -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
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

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",  # Tự động chia đều lên 2x T4
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    raw_train = load_dataset("json", data_files=TRAIN_FILE, split="train")
    raw_eval = load_dataset("json", data_files=EVAL_FILE, split="train")

    def format_chat(example: dict) -> dict[str, str]:
        text = tokenizer.apply_chat_template(
            example["messages"],
            tools=example.get("tools"),
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    train_ds = raw_train.map(format_chat, remove_columns=raw_train.column_names)
    eval_ds = raw_eval.map(format_chat, remove_columns=raw_eval.column_names)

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

    sft_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1.5e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=True,
        bf16=False,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=100,
        save_steps=100,
        save_total_limit=2,
        max_seq_length=2048,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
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
