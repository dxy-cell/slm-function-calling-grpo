import argparse
import unsloth  # 必须位于顶部，确保 Unsloth 正确 patch TRL/Transformers
from unsloth import FastLanguageModel, is_bfloat16_supported

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer


def main():
    parser = argparse.ArgumentParser(description="8GB VRAM QLoRA SFT Cold-Start for Function Calling")
    parser.add_argument("--model_name", type=str, default="unsloth/Qwen3-1.7B-bnb-4bit")
    parser.add_argument("--train_file", type=str, default="data/processed/sft_train.jsonl")
    parser.add_argument("--output_dir", type=str, default="outputs/qwen3_1.7b_fc_sft")
    parser.add_argument("--max_seq_length", type=int, default=1536)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    ds = load_dataset("json", data_files=args.train_file, split="train")

    def apply_chat_template(batch):
        texts = [
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    ds = ds.map(apply_chat_template, batched=True, remove_columns=ds.column_names)

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=False,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        num_train_epochs=args.epochs,
        optim="paged_adamw_8bit",
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        logging_steps=10,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        dataloader_pin_memory=False,
        seed=args.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=sft_config,
    )

    trainer.train()

    final_dir = f"{args.output_dir}/final_lora"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"SFT finished! LoRA adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
