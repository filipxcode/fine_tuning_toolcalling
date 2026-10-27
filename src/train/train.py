from unsloth import FastLanguageModel 
from unsloth.chat_templates import train_on_responses_only

import argparse
import copy
import json
import time
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data_openai"
HP_DIR = ROOT / "outputs" / "hp"
BASE_MODEL = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
MAX_SEQ_LEN = 4096
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def render(record, tokenizer):
    messages = copy.deepcopy(record["messages"])
    for m in messages:
        for tc in m.get("tool_calls", []):
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    return tokenizer.apply_chat_template(messages, tools=record["tools"], tokenize=False)


def load_split(name, tokenizer):
    with open(DATA_DIR / f"{name}_openai.jsonl") as f:
        records = [json.loads(line) for line in f if line.strip()]
    assert records[0]["messages"][0]["role"] == "system", f"{name}: brak SYSTEM_PROMPT w danych"
    texts = [render(r, tokenizer) for r in records]
    lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
    keep = [t for t, n in zip(texts, lengths) if n <= MAX_SEQ_LEN]
    print(f"{name}: {len(records)} rekordow, odrzucone za dlugie: {len(records) - len(keep)}")
    return Dataset.from_dict({"text": keep})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="nazwa wariantu = katalog outputs/hp/<name> = nazwa adaptera w vLLM")
    parser.add_argument("--base-model", default=BASE_MODEL, help="model bazowy (4-bit bitsandbytes)")
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=16, help="stale przy zmianie r (QLoRA, dodatek A.1)")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--dropout", type=float, default=0.0, help="lora_dropout")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="2 kroki, katalog <name>_smoke")
    args = parser.parse_args()

    out_dir = HP_DIR / (f"{args.name}_smoke" if args.smoke else args.name)
    assert args.smoke or not out_dir.exists(), f"{out_dir} juz istnieje"

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model, max_seq_length=MAX_SEQ_LEN, load_in_4bit=True, dtype=None,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.r,
        target_modules=TARGET_MODULES,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
    )
    train_ds = load_split("train", tokenizer)
    val_ds = load_split("val", tokenizer)

    use_bf16 = torch.cuda.is_bf16_supported()
    sft_config = SFTConfig(
        output_dir=str(out_dir),
        dataset_text_field="text",
        max_length=MAX_SEQ_LEN,
        packing=False,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        max_steps=2 if args.smoke else -1,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",  
        warmup_steps=0.03,  
        weight_decay=0.01,
        optim="adamw_8bit",
        bf16=use_bf16,
        fp16=not use_bf16,
        eval_strategy="steps",
        eval_steps=20,
        eval_on_start=True,
        per_device_eval_batch_size=2,
        save_strategy="epoch",  
        load_best_model_at_end=False, 
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        seed=args.seed,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, train_dataset=train_ds, eval_dataset=val_ds, args=sft_config,
    )
    trainer = train_on_responses_only(
        trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n",
    )

    t0 = time.perf_counter()
    result = trainer.train()
    train_time = time.perf_counter() - t0

    adapter_dir = out_dir / "final_adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    pd.DataFrame(trainer.state.log_history).to_csv(out_dir / "log_history.csv", index=False)
    summary = {
        **vars(args),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "global_steps": trainer.state.global_step,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "train_loss": result.metrics.get("train_loss"),
        "train_time_s": round(train_time, 1),
        "gpu": torch.cuda.get_device_name(0),
    }
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("adapter:", adapter_dir)


if __name__ == "__main__":
    main()
