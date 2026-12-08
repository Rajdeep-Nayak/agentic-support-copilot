"""LoRA fine-tune a small open model into the triage router, then merge it for vLLM.

    pip install -e ".[train]"
    python -m router.build_train_data
    python -m router.train --out router-out                   # free Colab/Kaggle T4: ~15-25 min
    python -m router.train --out router-out --push you/novamart-router   # also upload to HF Hub

Training format matches inference exactly: the prompt is the base model's chat template applied
to [system = TRIAGE_PROMPT, user = message] with thinking disabled (what vLLM builds when the app
sends chat_template_kwargs={"enable_thinking": false}), and the completion is the label JSON plus
the end-of-turn token. Loss is computed on the completion only.
"""

import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
FIELDS = ("intent", "priority", "sentiment", "needs_human", "summary")  # Triage field order


def target(row: dict) -> str:
    return json.dumps({k: row[k] for k in FIELDS}, ensure_ascii=False)


def to_prompt_completion(tokenizer, rows: list[dict]) -> dict:
    from app.agent.triage import TRIAGE_PROMPT

    prompts, completions = [], []
    for r in rows:
        prompts.append(
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": TRIAGE_PROMPT},
                    {"role": "user", "content": r["message"]},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        completions.append(target(r) + tokenizer.eos_token)
    return {"prompt": prompts, "completion": completions}


def load(name: str) -> list[dict]:
    return [json.loads(x) for x in (DATA / f"{name}.jsonl").read_text("utf-8").splitlines() if x]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out", default="router-out")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=-1, help="for a quick smoke run")
    ap.add_argument("--limit", type=int, help="train on the first N examples only")
    ap.add_argument("--push", help="Hugging Face repo id to upload the merged model to")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()  # T4 has no bf16: use fp16 there
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    train_rows, val_rows = load("train"), load("val")
    if args.limit:
        train_rows, val_rows = train_rows[: args.limit], val_rows[: max(8, args.limit // 10)]
    train = Dataset.from_dict(to_prompt_completion(tokenizer, train_rows))
    val = Dataset.from_dict(to_prompt_completion(tokenizer, val_rows))
    print("example:\n" + train[0]["prompt"] + train[0]["completion"])

    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16 if bf16 else torch.float32
    )
    config = SFTConfig(
        output_dir=f"{args.out}/checkpoints",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=1,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        max_length=512,
        completion_only_loss=True,
        bf16=bf16,
        fp16=cuda and not bf16,
        logging_steps=10,
        eval_strategy="steps" if args.max_steps < 0 else "no",
        eval_steps=50,
        save_strategy="no",
        report_to="none",
        seed=7,
    )
    peft_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train,
        eval_dataset=val,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    if args.max_steps < 0:
        print("final eval:", trainer.evaluate())

    adapter_dir, merged_dir = Path(args.out) / "adapter", Path(args.out) / "merged"
    trainer.model.save_pretrained(adapter_dir)
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    print(f"saved LoRA adapter to {adapter_dir} and merged model to {merged_dir}")
    if args.push:
        merged.push_to_hub(args.push, private=True)
        tokenizer.push_to_hub(args.push, private=True)
        print(f"pushed to https://huggingface.co/{args.push}")


if __name__ == "__main__":
    main()
