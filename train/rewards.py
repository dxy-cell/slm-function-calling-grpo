import json
import re
from typing import Any

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def extract_text(completion: Any) -> str:
    """兼容 TRL 对话列表结构与纯字符串结构。"""
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return str(completion[0].get("content", ""))
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def parse_tool_calls(text: str) -> tuple[list[dict], bool]:
    """解析输出中的所有 <tool_call> 块。

    Returns:
        (parsed_calls, all_valid):
            - 若没有任何 <tool_call> 标签，返回 ([], True) 表示合法的无调用回复
            - 若存在标签但任一块 JSON 非法或缺少 name/arguments，返回 ([], False)
            - 若全部合法，返回 (parsed_calls, True)
    """
    blocks = TOOL_CALL_RE.findall(text)
    if not blocks:
        if "<tool_call>" in text or "</tool_call>" in text:
            return [], False
        return [], True

    parsed = []
    for blk in blocks:
        try:
            obj = json.loads(blk)
            if (
                isinstance(obj, dict)
                and isinstance(obj.get("name"), str)
                and obj["name"].strip() != ""
                and isinstance(obj.get("arguments"), dict)
            ):
                parsed.append({"name": obj["name"].strip(), "arguments": obj["arguments"]})
            else:
                return [], False
        except json.JSONDecodeError:
            return [], False
    return parsed, True


def normalize_value(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, list):
        return [normalize_value(x) for x in v]
    if isinstance(v, dict):
        return {k: normalize_value(val) for k, val in sorted(v.items())}
    return v


def normalize_call(call: dict) -> dict:
    return {
        "name": str(call["name"]).strip(),
        "arguments": normalize_value(call.get("arguments", {})),
    }


def score_single_call(pred: dict, gold: dict) -> float:
    """单个工具调用细粒度评分，满分 1.0：
    - 函数名精确匹配: 0.3
    - 参数键集合 F1: 0.3
    - 参数值精确匹配率: 0.4
    """
    if pred["name"].strip() != gold["name"].strip():
        return 0.0

    score = 0.3
    p_args = pred.get("arguments", {})
    g_args = gold.get("arguments", {})
    p_keys, g_keys = set(p_args.keys()), set(g_args.keys())

    if not g_keys and not p_keys:
        return 1.0
    if not g_keys or not p_keys:
        return score

    inter = p_keys & g_keys
    precision = len(inter) / len(p_keys)
    recall = len(inter) / len(g_keys)
    key_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    score += 0.3 * key_f1

    val_matches = sum(1 for k in inter if normalize_value(p_args[k]) == normalize_value(g_args[k]))
    val_acc = val_matches / max(len(g_keys), len(p_keys))
    score += 0.4 * val_acc
    return score


def is_exact_match(pred_calls: list[dict], gold_calls: list[dict]) -> bool:
    """判断两组调用列表是否在无序集合意义下 AST 完全一致。"""
    if len(pred_calls) != len(gold_calls):
        return False
    norm_p = sorted(
        json.dumps(normalize_call(c), sort_keys=True, ensure_ascii=False) for c in pred_calls
    )
    norm_g = sorted(
        json.dumps(normalize_call(c), sort_keys=True, ensure_ascii=False) for c in gold_calls
    )
    return norm_p == norm_g


def format_reward(completions, answers=None, **kwargs) -> list[float]:
    """校验 <think> 与 <tool_call> 结构合规性。"""
    rewards = []
    if answers is None:
        answers = [None] * len(completions)

    for comp, ans_str in zip(completions, answers):
        text = extract_text(comp)
        has_think = bool(THINK_RE.search(text))
        calls, all_valid = parse_tool_calls(text)

        if not all_valid:
            rewards.append(0.0)
            continue

        gold_calls = None
        if ans_str is not None:
            gold_calls = json.loads(ans_str) if isinstance(ans_str, str) else ans_str

        if gold_calls is not None and len(gold_calls) > 0 and len(calls) == 0:
            rewards.append(0.0)
            continue

        rewards.append(1.0 if has_think else 0.7)
    return rewards


def tool_accuracy_reward(completions, answers, **kwargs) -> list[float]:
    """多工具调用细粒度准确率奖励（支持并行无序匹配与负样本拒答）。"""
    rewards = []
    for comp, ans_str in zip(completions, answers):
        text = extract_text(comp)
        gold_calls = json.loads(ans_str) if isinstance(ans_str, str) else ans_str
        pred_calls, all_valid = parse_tool_calls(text)

        if not all_valid:
            rewards.append(0.0)
            continue

        if not gold_calls:
            rewards.append(1.0 if not pred_calls else 0.0)
            continue

        if not pred_calls:
            rewards.append(0.0)
            continue

        used_pred = set()
        total_match = 0.0
        for g in gold_calls:
            best_idx, best_s = -1, -1.0
            for idx, p in enumerate(pred_calls):
                if idx in used_pred:
                    continue
                s = score_single_call(p, g)
                if s > best_s:
                    best_s, best_idx = s, idx
            if best_idx != -1:
                used_pred.add(best_idx)
                total_match += best_s

        rewards.append(total_match / max(len(gold_calls), len(pred_calls)))
    return rewards


def conciseness_reward(completions, **kwargs) -> list[float]:
    """软长度约束：避免思维链过长导致 512 token 截断。"""
    rewards = []
    for comp in completions:
        text = extract_text(comp)
        m = THINK_RE.search(text)
        if not m:
            rewards.append(0.0)
            continue
        think_len = len(m.group(1).strip())
        if 15 <= think_len <= 400:
            rewards.append(1.0)
        elif think_len > 400:
            rewards.append(max(0.0, 1.0 - (think_len - 400) / 600.0))
        else:
            rewards.append(0.3)
    return rewards
