import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
from rewards import is_exact_match, normalize_value, parse_tool_calls


def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def generate_local(samples: list[dict], model_path: str, max_new_tokens: int, max_seq_length: int) -> list[str]:
    import torch
    import unsloth
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    outputs = []
    for item in tqdm(samples, desc=f"Evaluating local ({model_path})"):
        prompt_text = tokenizer.apply_chat_template(
            item["prompt"], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = gen_ids[0][inputs["input_ids"].shape[1] :]
        outputs.append(tokenizer.decode(new_tokens, skip_special_tokens=True))
    return outputs


def generate_api(samples: list[dict], api_base: str, api_key: str, model_name: str, max_new_tokens: int) -> list[str]:
    from openai import OpenAI

    client = OpenAI(base_url=api_base, api_key=api_key)
    outputs = []
    for item in tqdm(samples, desc=f"Evaluating API ({model_name})"):
        resp = client.chat.completions.create(
            model=model_name,
            messages=item["prompt"],
            max_tokens=max_new_tokens,
            temperature=0.0,
        )
        outputs.append(resp.choices[0].message.content or "")
    return outputs


def evaluate_predictions(samples: list[dict], predictions: list[str]) -> tuple[dict, list[dict]]:
    total = len(samples)
    exact_matches = 0
    format_errors = 0

    fn_tp = fn_fp = fn_fn = 0
    arg_matched_calls = 0
    arg_total_matched_fn_calls = 0
    neg_total = 0
    neg_correct = 0
    error_cases = []

    for idx, (item, pred_text) in enumerate(zip(samples, predictions)):
        gold_calls = json.loads(item["answers"]) if isinstance(item["answers"], str) else item["answers"]
        pred_calls, all_valid = parse_tool_calls(pred_text)

        if not all_valid:
            format_errors += 1

        if not gold_calls:
            neg_total += 1
            if all_valid and not pred_calls:
                neg_correct += 1
                exact_matches += 1
            else:
                error_cases.append({
                    "id": idx,
                    "type": "false_positive_tool_call",
                    "gold": gold_calls,
                    "pred_parsed": pred_calls,
                    "raw_output": pred_text,
                })
            continue

        if all_valid and is_exact_match(pred_calls, gold_calls):
            exact_matches += 1
        else:
            error_cases.append({
                "id": idx,
                "type": "format_error" if not all_valid else "mismatch",
                "gold": gold_calls,
                "pred_parsed": pred_calls,
                "raw_output": pred_text,
            })

        g_names = Counter(c["name"] for c in gold_calls)
        p_names = Counter(c["name"] for c in pred_calls) if all_valid else Counter()
        common = g_names & p_names
        fn_tp += sum(common.values())
        fn_fp += sum((p_names - g_names).values())
        fn_fn += sum((g_names - p_names).values())

        if all_valid:
            used = set()
            for g in gold_calls:
                for j, p in enumerate(pred_calls):
                    if j not in used and p["name"] == g["name"]:
                        used.add(j)
                        arg_total_matched_fn_calls += 1
                        if normalize_value(p["arguments"]) == normalize_value(g["arguments"]):
                            arg_matched_calls += 1
                        break

    precision = fn_tp / (fn_tp + fn_fp) if (fn_tp + fn_fp) else 0.0
    recall = fn_tp / (fn_tp + fn_fn) if (fn_tp + fn_fn) else 0.0
    fn_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    metrics = {
        "total_samples": total,
        "exact_match_pct": round(100.0 * exact_matches / total, 2) if total else 0.0,
        "function_name_f1_pct": round(100.0 * fn_f1, 2),
        "arg_exact_match_given_fn_pct": (
            round(100.0 * arg_matched_calls / arg_total_matched_fn_calls, 2)
            if arg_total_matched_fn_calls
            else 0.0
        ),
        "json_format_error_pct": round(100.0 * format_errors / total, 2) if total else 0.0,
        "neg_rejection_acc_pct": (
            round(100.0 * neg_correct / neg_total, 2) if neg_total else None
        ),
    }
    return metrics, error_cases


def main():
    parser = argparse.ArgumentParser(description="Unified Function Calling Benchmark")
    parser.add_argument("--mode", choices=["local", "api"], required=True)
    parser.add_argument("--model_path", type=str, required=True, help="本地模型/LoRA路径，或 API 模型名")
    parser.add_argument("--api_base", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--api_key", type=str, default="EMPTY")
    parser.add_argument("--test_file", type=str, default="data/processed/test.jsonl")
    parser.add_argument("--out_dir", type=str, default="outputs/eval_run")
    parser.add_argument("--max_samples", type=int, default=0, help=">0 时仅评测前 N 条用于快速验证")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_seq_length", type=int, default=1536)
    args = parser.parse_args()

    samples = load_jsonl(args.test_file)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    if args.mode == "local":
        preds = generate_local(samples, args.model_path, args.max_new_tokens, args.max_seq_length)
    else:
        preds = generate_api(samples, args.api_base, args.api_key, args.model_path, args.max_new_tokens)

    metrics, error_cases = evaluate_predictions(samples, preds)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with (out_dir / "error_cases.jsonl").open("w", encoding="utf-8") as f:
        for err in error_cases:
            f.write(json.dumps(err, ensure_ascii=False) + "\n")

    print("\n=== Benchmark Summary ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"Saved metrics and {len(error_cases)} error cases to {out_dir}/")


if __name__ == "__main__":
    main()
