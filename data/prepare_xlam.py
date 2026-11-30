import argparse
import json
import random
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = """You are a precise function-calling assistant.
Analyze the user request and available tools inside <think>...</think> briefly (under 80 words),
then emit one or more tool calls using the exact format:
<tool_call>
{"name": "function_name", "arguments": {"arg1": "val1"}}
</tool_call>
If no tool is needed or no available tool matches the request, reply directly without <tool_call> tags."""


def _ensure_list(val: Any) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        return json.loads(val)
    raise ValueError(f"Unsupported field type: {type(val)}")


def _ensure_json_str(val: Any) -> str:
    if isinstance(val, str):
        return val
    return json.dumps(val, ensure_ascii=False)


def build_user_prompt(query: str, tools_json: str) -> str:
    return f"Available tools:\n{tools_json}\n\nUser query:\n{query}"


def is_valid_sample(example: dict, max_chars: int = 2600) -> bool:
    try:
        query = str(example["query"]).strip()
        tools = _ensure_list(example["tools"])
        answers = _ensure_list(example["answers"])
        if not query or not tools or not answers:
            return False
        for call in answers:
            if not isinstance(call, dict):
                return False
            if not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
                return False
        tools_str = _ensure_json_str(tools)
        if len(tools_str) + len(query) > max_chars:
            return False
        return True
    except Exception:
        return False


def make_negative_sample(example: dict, rng: random.Random) -> dict | None:
    """构造负样本：从候选工具列表中移除标准答案所需的工具，期望模型拒答且不调用工具。"""
    tools = _ensure_list(example["tools"])
    answers = _ensure_list(example["answers"])
    gold_names = {c["name"] for c in answers}
    remaining_tools = [t for t in tools if t.get("name") not in gold_names]
    if not remaining_tools:
        return None
    rng.shuffle(remaining_tools)
    return {
        "query": example["query"],
        "tools": json.dumps(remaining_tools, ensure_ascii=False),
        "answers": "[]",
    }


def format_for_grpo(example: dict) -> dict:
    tools_str = _ensure_json_str(example["tools"])
    answers_list = _ensure_list(example["answers"])
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(example["query"], tools_str)},
        ],
        "answers": json.dumps(answers_list, ensure_ascii=False),
        "num_calls": len(answers_list),
    }


def format_for_sft(example: dict) -> dict:
    tools_str = _ensure_json_str(example["tools"])
    answers_list = _ensure_list(example["answers"])
    if not answers_list:
        assistant_content = (
            "<think>\nNone of the available tools can satisfy this request. "
            "I should decline calling a tool and explain briefly.\n</think>\n"
            "I cannot fulfill this request with the currently available tools."
        )
    else:
        tool_names = ", ".join(c["name"] for c in answers_list)
        tool_blocks = "\n".join(
            f"<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call>"
            for call in answers_list
        )
        assistant_content = (
            f"<think>\nThe request requires calling: {tool_names}. "
            f"Map user parameters accurately.\n</think>\n{tool_blocks}"
        )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(example["query"], tools_str)},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def load_raw_records(source: str, dataset_id: str, local_file: str | None) -> list[dict]:
    if source == "local":
        if not local_file:
            raise ValueError("--local_file is required when --source local")
        path = Path(local_file)
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and "data" in data:
                return data["data"]
            return data

    if source == "hf":
        from datasets import load_dataset
        ds = load_dataset(dataset_id, split="train")
        return list(ds)

    if source == "modelscope":
        from modelscope.msdatasets import MsDataset
        ds = MsDataset.load(dataset_id, split="train")
        return list(ds)

    raise ValueError(f"Unknown source: {source}")


def write_jsonl(records: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def inject_negatives(
    pos_records: list[dict],
    pool_records: list[dict],
    ratio: float,
    rng: random.Random,
) -> list[dict]:
    if ratio <= 0:
        return pos_records
    target_neg = int(len(pos_records) * ratio)
    neg_records = []
    for item in pool_records:
        if len(neg_records) >= target_neg:
            break
        neg = make_negative_sample(item, rng)
        if neg is not None:
            neg_records.append(neg)
    combined = list(pos_records) + neg_records
    rng.shuffle(combined)
    return combined


def main():
    parser = argparse.ArgumentParser(description="Prepare xLAM-60k for 8GB VRAM SFT & GRPO")
    parser.add_argument("--source", choices=["hf", "modelscope", "local"], default="hf")
    parser.add_argument(
        "--dataset_id",
        type=str,
        default=None,
        help="HF default: Salesforce/xlam-function-calling-60k; ModelScope default: LLM-Research/xlam-function-calling-60k",
    )
    parser.add_argument("--local_file", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="data/processed")
    parser.add_argument("--max_chars", type=int, default=2600)
    parser.add_argument("--sft_size", type=int, default=3000)
    parser.add_argument("--grpo_size", type=int, default=1500)
    parser.add_argument("--test_size", type=int, default=500)
    parser.add_argument("--neg_ratio", type=float, default=0.1, help="负样本比例（0 表示不加入）")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.dataset_id is None:
        args.dataset_id = (
            "LLM-Research/xlam-function-calling-60k"
            if args.source == "modelscope"
            else "Salesforce/xlam-function-calling-60k"
        )

    rng = random.Random(args.seed)
    print(f"Loading dataset from {args.source} ({args.local_file or args.dataset_id})...")
    raw = load_raw_records(args.source, args.dataset_id, args.local_file)
    print(f"Loaded {len(raw)} raw records.")

    valid = [r for r in raw if is_valid_sample(r, max_chars=args.max_chars)]
    print(f"Filtered to {len(valid)} valid records (max_chars={args.max_chars}).")

    # 按 query 去重，避免训练/测试集数据泄漏
    seen_queries = set()
    deduped = []
    for r in valid:
        q_norm = str(r["query"]).strip().lower()
        if q_norm not in seen_queries:
            seen_queries.add(q_norm)
            deduped.append(r)
    rng.shuffle(deduped)
    print(f"Deduplicated to {len(deduped)} unique queries.")

    hard = [r for r in deduped if len(_ensure_list(r["answers"])) >= 2]
    easy = [r for r in deduped if len(_ensure_list(r["answers"])) == 1]
    print(f"Split pool -> hard (>=2 calls): {len(hard)}, easy (1 call): {len(easy)}")

    # 切分策略：测试集 50/50 平衡，GRPO 偏向多工具难例 (2/3 hard)，SFT 覆盖基础 + 部分难例
    test_hard_n = min(args.test_size // 2, len(hard))
    test_easy_n = min(args.test_size - test_hard_n, len(easy))
    test_pos = hard[:test_hard_n] + easy[:test_easy_n]

    grpo_hard_start = test_hard_n
    grpo_hard_n = min(int(args.grpo_size * 0.67), len(hard) - grpo_hard_start)
    grpo_easy_start = test_easy_n
    grpo_easy_n = min(args.grpo_size - grpo_hard_n, len(easy) - grpo_easy_start)
    grpo_pos = (
        hard[grpo_hard_start : grpo_hard_start + grpo_hard_n]
        + easy[grpo_easy_start : grpo_easy_start + grpo_easy_n]
    )

    sft_hard_start = grpo_hard_start + grpo_hard_n
    sft_easy_start = grpo_easy_start + grpo_easy_n
    sft_hard_n = min(int(args.sft_size * 0.2), len(hard) - sft_hard_start)
    sft_easy_n = min(args.sft_size - sft_hard_n, len(easy) - sft_easy_start)
    sft_pos = (
        hard[sft_hard_start : sft_hard_start + sft_hard_n]
        + easy[sft_easy_start : sft_easy_start + sft_easy_n]
    )

    # 从剩余未使用样本池中构造负样本，避免任何泄漏
    neg_pool = hard[sft_hard_start + sft_hard_n :] + easy[sft_easy_start + sft_easy_n :]
    rng.shuffle(neg_pool)

    n1 = len(neg_pool) // 3
    n2 = 2 * len(neg_pool) // 3
    sft_raw = inject_negatives(sft_pos, neg_pool[:n1], args.neg_ratio, rng)
    grpo_raw = inject_negatives(grpo_pos, neg_pool[n1:n2], args.neg_ratio, rng)
    test_raw = inject_negatives(test_pos, neg_pool[n2:], args.neg_ratio, rng)

    out_dir = Path(args.out_dir)
    write_jsonl([format_for_sft(r) for r in sft_raw], out_dir / "sft_train.jsonl")
    write_jsonl([format_for_grpo(r) for r in grpo_raw], out_dir / "grpo_train.jsonl")
    write_jsonl([format_for_grpo(r) for r in test_raw], out_dir / "test.jsonl")

    print(
        f"Done! Saved to {out_dir}/ -> "
        f"sft_train: {len(sft_raw)}, grpo_train: {len(grpo_raw)}, test: {len(test_raw)}"
    )


if __name__ == "__main__":
    main()
