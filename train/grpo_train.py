import argparse
import os
import unsloth  # 必须位于顶部，确保 Unsloth 正确 patch TRL/Transformers
from unsloth import FastLanguageModel, is_bfloat16_supported

from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

from rewards import conciseness_reward, format_reward, tool_accuracy_reward

import gc
import torch
from transformers import TrainerCallback

class MemoryCleanupCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 20 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
def is_peft_adapter_dir(path: str) -> bool:
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, "adapter_config.json"))


def main():
    parser = argparse.ArgumentParser(description="8GB VRAM GRPO Post-Training for Function Calling")
    parser.add_argument(
        "--model_path",
        type=str,
        default="outputs/qwen3_1.7b_fc_sft/final_lora",
        help="可传入 SFT 产出的 LoRA 目录，或基座模型名 unsloth/Qwen3-1.7B-bnb-4bit",
    )
    parser.add_argument("--train_file", type=str, default="data/processed/grpo_train.jsonl")
    parser.add_argument("--output_dir", type=str, default="outputs/qwen3_1.7b_fc_grpo")
    parser.add_argument("--reward_mode", choices=["full", "acc_only"], default="full")
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--max_completion_length", type=int, default=512)
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.0, help="KL 惩罚系数，0.0 可免加载参考模型省显存")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--export_gguf", action="store_true", help="训练完成后导出 Q4_K_M GGUF")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    max_seq_len = args.max_prompt_length + args.max_completion_length

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=max_seq_len,
        load_in_4bit=True,
        fast_inference=False,  # 8GB 显存关闭 vLLM 共存，防止 OOM
    )

    if not is_peft_adapter_dir(args.model_path):
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
        )

    train_dataset = load_dataset("json", data_files=args.train_file, split="train")

    if args.reward_mode == "full":
        reward_funcs = [format_reward, tool_accuracy_reward, conciseness_reward]
        reward_weights = [0.2, 0.7, 0.1]
    else:
        reward_funcs = [tool_accuracy_reward]
        reward_weights = [1.0]

    training_args = GRPOConfig(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        optim="paged_adamw_8bit",
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        use_vllm=False,
        reward_weights=reward_weights,
        num_train_epochs=args.epochs,
        logging_steps=5,
        save_steps=50,
        dataloader_pin_memory=False,
        save_total_limit=2,
        seed=args.seed,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        callbacks=[MemoryCleanupCallback()],
    )

    trainer.train(resume_from_checkpoint=True)

    final_dir = f"{args.output_dir}/final_lora"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"GRPO finished! LoRA adapter saved to {final_dir}")

    if args.export_gguf:
        gguf_dir = f"{args.output_dir}/gguf_q4km"
        print(f"Exporting Q4_K_M GGUF to {gguf_dir}...")
        model.save_pretrained_gguf(
            gguf_dir,
            tokenizer,
            quantization_method="q4_k_m",
        )
        print("GGUF export completed!")


if __name__ == "__main__":
    main()
