import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))

from prepare_xlam import format_for_grpo, format_for_sft, is_valid_sample, make_negative_sample
from rewards import conciseness_reward, format_reward, tool_accuracy_reward
from benchmark import evaluate_predictions


class TestRewardsAndPipeline(unittest.TestCase):
    def test_exact_single_call(self):
        comp = [[{
            "role": "assistant",
            "content": (
                "<think>Need weather tool for Tokyo.</think>\n"
                '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "C"}}\n</tool_call>'
            ),
        }]]
        ans = [json.dumps([{"name": "get_weather", "arguments": {"city": "tokyo", "unit": "c"}}])]
        self.assertEqual(format_reward(comp, answers=ans), [1.0])
        self.assertAlmostEqual(tool_accuracy_reward(comp, ans)[0], 1.0)
        self.assertEqual(conciseness_reward(comp), [1.0])

    def test_parallel_unordered_calls_and_extra_penalty(self):
        gold = [
            {"name": "add", "arguments": {"a": 1, "b": 2}},
            {"name": "mul", "arguments": {"x": 3, "y": 4}},
        ]
        comp_ok = [(
            "<think>Call both math tools in parallel.</think>\n"
            '<tool_call>{"name": "mul", "arguments": {"y": 4.0, "x": 3}}</tool_call>\n'
            '<tool_call>{"name": "add", "arguments": {"a": 1, "b": 2}}</tool_call>'
        )]
        self.assertAlmostEqual(tool_accuracy_reward(comp_ok, [json.dumps(gold)])[0], 1.0)

        comp_extra = [(
            "<think>Call tools.</think>\n"
            '<tool_call>{"name": "mul", "arguments": {"x": 3, "y": 4}}</tool_call>\n'
            '<tool_call>{"name": "add", "arguments": {"a": 1, "b": 2}}</tool_call>\n'
            '<tool_call>{"name": "hallucinated", "arguments": {}}</tool_call>'
        )]
        self.assertAlmostEqual(tool_accuracy_reward(comp_extra, [json.dumps(gold)])[0], 2.0 / 3.0, places=4)

    def test_negative_sample(self):
        comp_ok = ["<think>No matching tool available in list.</think>\nSorry, no suitable tool."]
        comp_bad = ['<think>Trying anyway.</think>\n<tool_call>{"name": "foo", "arguments": {}}</tool_call>']
        ans = ["[]"]
        self.assertEqual(tool_accuracy_reward(comp_ok, ans), [1.0])
        self.assertEqual(tool_accuracy_reward(comp_bad, ans), [0.0])

    def test_malformed_json(self):
        comp_bad = ["<think>Bad json.</think>\n<tool_call>{bad json}</tool_call>"]
        ans = [json.dumps([{"name": "foo", "arguments": {}}])]
        self.assertEqual(format_reward(comp_bad, answers=ans), [0.0])
        self.assertEqual(tool_accuracy_reward(comp_bad, ans), [0.0])

    def test_data_prep_and_negative_construction(self):
        sample = {
            "query": "Check weather in Tokyo",
            "tools": json.dumps([
                {"name": "get_weather", "description": "weather"},
                {"name": "get_time", "description": "time"},
            ]),
            "answers": json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}]),
        }
        self.assertTrue(is_valid_sample(sample))
        sft_item = format_for_sft(sample)
        self.assertEqual(len(sft_item["messages"]), 3)
        neg = make_negative_sample(sample, random.Random(0))
        self.assertIsNotNone(neg)
        self.assertEqual(neg["answers"], "[]")
        grpo_neg = format_for_grpo(neg)
        self.assertEqual(grpo_neg["num_calls"], 0)

    def test_benchmark_metrics(self):
        samples = [
            {"answers": json.dumps([{"name": "get_weather", "arguments": {"city": "NYC"}}])},
            {"answers": "[]"},
        ]
        preds = [
            '<think>Call weather.</think><tool_call>{"name": "get_weather", "arguments": {"city": "nyc"}}</tool_call>',
            "<think>No tool needed.</think>No available tool.",
        ]
        metrics, errs = evaluate_predictions(samples, preds)
        self.assertEqual(metrics["exact_match_pct"], 100.0)
        self.assertEqual(metrics["function_name_f1_pct"], 100.0)
        self.assertEqual(metrics["neg_rejection_acc_pct"], 100.0)
        self.assertEqual(len(errs), 0)


if __name__ == "__main__":
    unittest.main()
