# SLM Function Calling with SFT + GRPO (`Qwen3-1.7B`)

[![Model](https://img.shields.io/badge/Base%20Model-Qwen3--1.7B-blue)](https://huggingface.co/unsloth/Qwen3-1.7B-bnb-4bit)
[![Framework](https://img.shields.io/badge/Framework-Unsloth%20%7C%20TRL%20%7C%20llama.cpp-orange)](https://github.com/unslothai/unsloth)
[![Hardware](https://img.shields.io/badge/VRAM-8GB%20RTX%204060-green)]()
[![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey)]()

在单卡 **8GB 显存（RTX 4060 Laptop）** 约束下，将 1.7B 端侧小模型（`Qwen3-1.7B`）通过 **数据工程 → QLoRA SFT 冷启动 → 复合规则奖励 GRPO 强化学习 → INT4 GGUF 量化部署** 全链路改造为高可靠、低显存、零 API 费用的本地工具调用（Function Calling）引擎。

---

## 核心亮点

- **8GB 消费级显存全链路跑通**：完整覆盖数据清洗、QLoRA SFT、GRPO 强化学习、GGUF `Q4_K_M` 量化与 `llama-server` OpenAI 兼容服务化部署。
- **显著的端到端提分**：在 550 条多工具测试集（含 10% 负样本）上，端到端 Exact Match 从 Base 基线的 **49.27%** 提升至 **79.27%（+30.00%）**，Function Name F1 达 **97.78%**。
- **可自动验证的复合规则奖励（GRPO）**：结合协议格式校验、工具名/参数键/参数值细粒度打分、冗余调用惩罚与思维链长度约束，针对性修复 SFT 阶段的重复调用与误拒答问题。
- **端侧低显存服务化**：导出约 **1.1 GB** 的 `Q4_K_M` GGUF 权重，本地推理显存占用约 **1.5–2 GB**，量化后工具选择 F1 保持 **98.28%**、JSON 格式错误率低至 **0.18%**、负样本拒答率达 **98.00%**，可直接作为 LangGraph 等 Agent 系统的本地工具路由节点。

---

## 核心实验结果

### 1. 四阶段全量消融对比（550 条测试集）

测试集基于 `xlam-function-calling-60k` 去重划分，并混入 10% 无可用工具的负样本以评估幻觉抑制能力：

| 实验阶段 | Exact Match | Function Name F1 | Arg Exact Match (Given Fn) | JSON Format Error | Neg Rejection Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base (`Qwen3-1.7B-4bit`)** | 49.27% | 69.37% | 82.57% | 0.91% | 96.00% |
| **+ QLoRA SFT（冷启动）** | 78.18% | 97.54% | 84.24% | 0.36% | 94.00% |
| **+ GRPO（复合规则奖励）** | **79.27%** | 97.78% | **84.63%** | 0.36% | 94.00% |
| **+ GGUF `Q4_K_M` (`llama-server`)** | 76.36% | **98.28%** | 81.70% | **0.18%** | **98.00%** |

### 2. 端侧推理性能压测

硬件环境：Windows + NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM)，使用 `llama-server` 加载 `Q4_K_M` GGUF（`-ngl 99 -c 4096`），随机抽样 50 条真实测试样本压测结果：

| 指标 | 实测数值 |
| :--- | :---: |
| **模型文件体积 (`Q4_K_M`)** | ~1.1 GB |
| **推理显存占用** | ~1.5 – 2.0 GB |
| **Mean TTFT / P95 TTFT** | 1.914 s / 3.425 s |
| **Mean E2E Latency / P95 E2E** | 3.216 s / 5.043 s |
| **Approx Streaming Throughput** | 12.84 chunks/s |

---

## 错例归因与工程洞察

1. **Base → SFT（+28.91% EM）**：Base 模型在零样本工具调用中存在两大硬伤——频繁漏写 `<tool_call>` 协议标签（直接输出裸 JSON 导致线上解析器失败）以及 `<think>` 思维链过长触发 512 token 截断。SFT 冷启动有效对齐了严格协议格式与精简思维链。
2. **SFT → GRPO（+1.09% EM）**：GRPO 精准修复了 SFT 阶段残留的**冗余重复调用**、函数名拼写漂移及正样本误拒答问题。对 GRPO 残留错例的人工复核表明，大量失分已逼近数据集标注天花板（如单复数 `events` vs `event`、国家代码别名 `uk` vs `gb`、表达式空格差异，以及原数据标注将数组写为字符串 `"list(range(1, 11))"` 等标注噪声）。
3. **INT4 量化权衡与 TTFT 分析**：
   - `Q4_K_M` 量化对**工具路由与格式遵循几乎无损**（Function F1 `98.28%`、格式错误率 `0.18%`、拒答率 `98.00%`），精度衰减主要集中在细粒度参数抽取（Arg EM 下降 2.93%）。
   - `llama-server` 默认开启 Qwen3 思维链分离（将 `<think>` 路由至 `reasoning_content` 字段），客户端测得的 `1.914s` Mean TTFT 实际包含“Prompt 预填充 + 隐式思维链生成”总耗时；若生产路由场景关闭思考模式（如 `--reasoning-budget 0`），首字延迟可进一步大幅压缩。

---

## 项目结构

```text
slm-function-calling-grpo/
├── data/
│   ├── prepare_data.py         # 数据清洗、去重、10%负样本构造与 SFT/GRPO/Test 划分
│   └── processed/              # 处理后的 jsonl 数据集（已加入 .gitignore）
├── train/
│   ├── rewards.py              # 协议解析器与 GRPO 复合规则奖励函数
│   ├── sft_qlora.py            # 阶段一：QLoRA SFT 冷启动训练脚本
│   └── grpo_train.py           # 阶段二：基于规则奖励的 GRPO 强化学习脚本
├── eval/
│   └── benchmark.py            # 本地权重 / OpenAI 兼容 API 统一评测脚本
├── serve/
│   └── bench_speed.py          # 本地推理服务 TTFT / E2E / 吞吐压测脚本
├── tests/                      # 奖励函数与解析器单元测试
├── outputs/
│   ├── eval_base/metrics.json      # Base 基线指标
│   ├── eval_sft/metrics.json       # SFT 指标
│   ├── eval_grpo/metrics.json      # GRPO 指标
│   └── eval_gguf_q4km/metrics.json # GGUF Q4_K_M 指标
├── .gitignore
└── README.md
```

---

## 快速复现指南

### 1. 环境准备

推荐使用 Conda 创建 Python 3.11/3.12 环境，并确保安装与本机驱动匹配的 **CUDA 版 PyTorch** 与 `unsloth`：

```powershell
conda create -n unsloth_env python=3.11 -y
conda activate unsloth_env
# 按本机 CUDA 版本安装 PyTorch CUDA，再安装 unsloth、trl、datasets、openai 等依赖
```

运行单元测试验证解析器与奖励函数：

```powershell
python -m unittest discover -s tests -v
```

### 2. 基线评测与阶段一：QLoRA SFT 冷启动

```powershell
# 全量 Base 基线评测
python eval/benchmark.py --mode local --model_path unsloth/Qwen3-1.7B-bnb-4bit --test_file data/processed/test.jsonl --out_dir outputs/eval_base

# QLoRA SFT 训练（针对 8GB 显存与 Windows 内存优化参数）
python train/sft_qlora.py `
  --model_name unsloth/Qwen3-1.7B-bnb-4bit `
  --train_file data/processed/sft_train.jsonl `
  --output_dir outputs/qwen3_1.7b_fc_sft `
  --batch_size 1 --grad_accum 16 --max_seq_length 1280

# SFT 权重评测
python eval/benchmark.py --mode local --model_path outputs/qwen3_1.7b_fc_sft/final_lora --test_file data/processed/test.jsonl --out_dir outputs/eval_sft
```

### 3. 阶段二：GRPO 强化学习

```powershell
# 基于 SFT 权重继续进行复合规则奖励 GRPO 训练
python train/grpo_train.py `
  --model_path outputs/qwen3_1.7b_fc_sft/final_lora `
  --train_file data/processed/grpo_train.jsonl `
  --output_dir outputs/qwen3_1.7b_fc_grpo `
  --reward_mode full --max_completion_length 256 --epochs 0.5

# GRPO 权重评测
python eval/benchmark.py --mode local --model_path outputs/qwen3_1.7b_fc_grpo/final_lora --test_file data/processed/test.jsonl --out_dir outputs/eval_grpo
```

### 4. 阶段三：GGUF 量化导出与 `llama-server` 本地部署

```powershell
# 导出 Q4_K_M GGUF（建议指向剩余空间 >= 10GB 的磁盘）
python -c "import unsloth; from unsloth import FastLanguageModel; m, t = FastLanguageModel.from_pretrained('outputs/qwen3_1.7b_fc_grpo/final_lora', max_seq_length=1536, load_in_4bit=True); m.save_pretrained_gguf('D:/qwen3_1.7b_fc_grpo_gguf', t, quantization_method='q4_k_m')"

# 启动本地 OpenAI 兼容服务（需下载 Windows CUDA 版 llama.cpp 及对应 cudart 依赖）
llama-server.exe -m "D:/qwen3_1.7b_fc_grpo_gguf/Qwen3-1.7B.Q4_K_M.gguf" --port 8080 -c 4096 -ngl 99
```

另开终端执行量化后精度复测与速度压测：

```powershell
python eval/benchmark.py --mode api --api_base http://127.0.0.1:8080/v1 --model_path local-gguf --test_file data/processed/test.jsonl --out_dir outputs/eval_gguf_q4km
python serve/bench_speed.py --api_base http://127.0.0.1:8080/v1 --model local-gguf --test_file data/processed/test.jsonl --num_samples 50
```

---

## 8GB 显存与 Windows 内存优化实践

在消费级笔记本（RTX 4060 8GB + 16GB RAM）上训练时，针对 `MemoryError` 和显存瓶颈采取了以下工程优化：
- **等效批次拆分**：将单卡 `batch_size` 降至 `1` 并提高 `grad_accum=16`，保持总有效批次不变的同时避免共享 GPU 内存向系统 RAM 换页。
- **按步断点与内存回收**：关闭 `dataloader_pin_memory=False`，配置 `save_steps=50` 防中断白跑，并在 GRPO 中通过 `TrainerCallback` 每 20 步主动触发 `gc.collect()` 与 `torch.cuda.empty_cache()`。
- **生成长度收紧**：SFT 冷启动后思维链已足够精简，GRPO 阶段将 `max_completion_length` 从 `512` 压至 `256`，将采样显存与训练耗时降低近半。

---

## 接入下游 Agent 示例

部署好的本地服务完全兼容 OpenAI API，可直接接入 LangChain / LangGraph 多智能体系统作为本地路由或工具执行器：

```python
from langchain_openai import ChatOpenAI

local_llm = ChatOpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="local",
    model="local-gguf",
    temperature=0.0,
)
```