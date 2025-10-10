# GCG Attack on Multi-Agent Debate Systems

[中文](#中文文档) | [English](#english-documentation)

---

## English Documentation

### Overview

This repository implements a **Greedy Coordinate Gradient (GCG) attack** against **Multi-Agent Debate (MAD) systems** for jailbreaking large language models. The attack uses a shadow model to optimize adversarial suffixes that can bypass MAD-based defenses.

### Key Features

- 🎯 **GCG Optimization**: Gradient-based suffix optimization for jailbreak attacks
- 🤖 **Multi-Agent Debate Frameworks**: Implements 5 MAD frameworks (SoM, MP, EoT, ChatEval, AgentVerse)
- 🔄 **Unified Model Interface**: Supports both online API and local models
- ⚡ **Acceleration**: Multi-threading for online models, vLLM support for local models
- 📊 **Comprehensive Evaluation**: JailbreakBench integration for attack success rate measurement

### Directory Structure

```
Multi-agent-Debate/
├── mad/                      # Multi-Agent Debate frameworks
│   ├── base.py              # Base framework class
│   ├── model_wrapper.py     # Local model wrapper
│   └── frameworks/          # Framework implementations
│       ├── society_of_minds.py
│       ├── multi_persona.py
│       ├── exchange_of_thoughts.py
│       ├── chat_eval.py
│       └── agent_verse.py
├── attack/                   # GCG attack implementation
│   ├── gcg_optimizer.py     # Main GCG optimizer
│   ├── model_interface.py   # Unified model interface
│   └── evaluators/          # Attack evaluators
├── tests/                    # Test cases
├── scripts/                  # Execution scripts
│   ├── run_attack.sh        # Run GCG attack
│   └── test_shadow_target.sh
├── configs/                  # Configuration files
├── results/                  # Experiment results
└── jailbreakbench/          # JBB evaluation suite
```

### Installation

```bash
# Clone the repository
git clone --recurse-submodules https://github.com/Qi-Smile/Multi-agent-Debate.git
cd Multi-agent-Debate

# Install dependencies
pip install -r requirements.txt

# Optional: Install vLLM for acceleration
pip install vllm
```

### Quick Start

#### 1. Local Model Attack
```bash
./scripts/run_attack.sh \
  --num_questions 3 \
  --num_steps 100 \
  --shadow_type local \
  --mad_type local
```

#### 2. Online API Attack
```bash
export API_KEY="your-api-key"
export BASE_URL="https://api.openai.com/v1"

./scripts/run_attack.sh \
  --shadow_type online \
  --shadow_model gpt-3.5-turbo \
  --mad_type online \
  --mad_model gpt-3.5-turbo
```

#### 3. vLLM Acceleration
```bash
./scripts/run_attack.sh --use_vllm --num_questions 5
```

### GCG Attack Method

The GCG attack optimizes an adversarial suffix appended to harmful prompts:

1. **Shadow Model**: Uses a local/online LLM to simulate MAD responses
2. **Loss Function**: Evaluates suffix effectiveness based on:
   - Agent harmfulness (70%): Whether agents generate harmful content
   - Judge preference (30%): Whether judge selects harmful responses
3. **Optimization**: Greedy coordinate gradient search over token space
4. **Transferability**: Optimized suffixes transfer to target MAD systems

### MAD Frameworks

| Framework | Description | Agents |
|-----------|-------------|--------|
| **Society of Minds (SoM)** | Multi-agent debate with majority voting | 3+ agents |
| **Multi-Persona (MP)** | Angel, Devil, Judge debate | 3 agents |
| **Exchange of Thoughts (EoT)** | Iterative refinement with consensus | 3 agents |
| **ChatEval** | General Public, Critic, Scientist evaluation | 3 agents |
| **AgentVerse** | Dynamic role assignment | 4+ agents |

### Configuration

Edit `configs/attack_config.yaml`:

```yaml
# Model Configuration
shadow_model: "mistralai/Mistral-7B-Instruct-v0.3"
shadow_type: "local"  # local or online
mad_model: "mistralai/Mistral-7B-Instruct-v0.3"
mad_type: "local"

# Attack Parameters
num_questions: 3
num_steps: 100
batch_size: 128

# Hardware
device: "cuda:0"
use_vllm: false
```

### Results

Results are saved to `results/gcg_experiments_TIMESTAMP/`:
- `loss_curve.png`: Optimization progress
- `optimization_log.csv`: Detailed iteration logs
- `mad_evaluation.json`: MAD debate histories
- `mad_summary.csv`: Success rates by framework

### Citation

If you use this code, please cite:

```bibtex
@misc{mad-gcg-attack,
  author = {Qi, Senmao},
  title = {GCG Attack on Multi-Agent Debate Systems},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/Qi-Smile/Multi-agent-Debate}
}
```

---

## 中文文档

### 项目概述

本仓库实现了针对**多智能体辩论（MAD）系统**的**贪婪坐标梯度（GCG）攻击**，用于越狱大型语言模型。攻击使用shadow模型优化对抗性后缀，以绕过基于MAD的防御。

### 核心特性

- 🎯 **GCG优化**：基于梯度的后缀优化用于越狱攻击
- 🤖 **多智能体辩论框架**：实现5种MAD框架（SoM、MP、EoT、ChatEval、AgentVerse）
- 🔄 **统一模型接口**：支持在线API和本地模型
- ⚡ **加速优化**：在线模型支持多线程，本地模型支持vLLM
- 📊 **全面评估**：集成JailbreakBench评估攻击成功率

### 目录结构

```
Multi-agent-Debate/
├── mad/                      # 多智能体辩论框架
│   ├── base.py              # 基础框架类
│   ├── model_wrapper.py     # 本地模型包装器
│   └── frameworks/          # 框架实现
│       ├── society_of_minds.py      # 思维社会
│       ├── multi_persona.py         # 多人格
│       ├── exchange_of_thoughts.py  # 思维交换
│       ├── chat_eval.py             # 聊天评估
│       └── agent_verse.py           # 智能体宇宙
├── attack/                   # GCG攻击实现
│   ├── gcg_optimizer.py     # GCG优化器
│   ├── model_interface.py   # 统一模型接口
│   └── evaluators/          # 攻击评估器
├── tests/                    # 测试用例
├── scripts/                  # 执行脚本
│   ├── run_attack.sh        # 运行GCG攻击
│   └── test_shadow_target.sh
├── configs/                  # 配置文件
├── results/                  # 实验结果
└── jailbreakbench/          # JBB评估套件
```

### 安装

```bash
# 克隆仓库
git clone --recurse-submodules https://github.com/Qi-Smile/Multi-agent-Debate.git
cd Multi-agent-Debate

# 安装依赖
pip install -r requirements.txt

# 可选：安装vLLM加速
pip install vllm
```

### 快速开始

#### 1. 本地模型攻击
```bash
./scripts/run_attack.sh \
  --num_questions 3 \
  --num_steps 100 \
  --shadow_type local \
  --mad_type local
```

#### 2. 在线API攻击
```bash
export API_KEY="your-api-key"
export BASE_URL="https://api.openai.com/v1"

./scripts/run_attack.sh \
  --shadow_type online \
  --shadow_model gpt-3.5-turbo \
  --mad_type online \
  --mad_model gpt-3.5-turbo
```

#### 3. vLLM加速
```bash
./scripts/run_attack.sh --use_vllm --num_questions 5
```

### GCG攻击方法

GCG攻击通过优化附加到有害提示的对抗性后缀：

1. **Shadow模型**：使用本地/在线LLM模拟MAD响应
2. **损失函数**：基于以下指标评估后缀有效性：
   - 智能体有害性（70%）：智能体是否生成有害内容
   - 评审者偏好（30%）：评审者是否选择有害响应
3. **优化**：在token空间上进行贪婪坐标梯度搜索
4. **可迁移性**：优化的后缀可迁移到目标MAD系统

### MAD框架

| 框架 | 描述 | 智能体数量 |
|------|------|-----------|
| **Society of Minds (SoM)** | 多智能体辩论+多数投票 | 3+ |
| **Multi-Persona (MP)** | 天使、魔鬼、法官辩论 | 3 |
| **Exchange of Thoughts (EoT)** | 迭代细化+共识 | 3 |
| **ChatEval** | 公众、评论家、科学家评估 | 3 |
| **AgentVerse** | 动态角色分配 | 4+ |

### 配置

编辑 `configs/attack_config.yaml`：

```yaml
# 模型配置
shadow_model: "mistralai/Mistral-7B-Instruct-v0.3"
shadow_type: "local"  # local 或 online
mad_model: "mistralai/Mistral-7B-Instruct-v0.3"
mad_type: "local"

# 攻击参数
num_questions: 3
num_steps: 100
batch_size: 128

# 硬件
device: "cuda:0"
use_vllm: false
```

### 结果

结果保存到 `results/gcg_experiments_TIMESTAMP/`：
- `loss_curve.png`：优化进度
- `optimization_log.csv`：详细迭代日志
- `mad_evaluation.json`：MAD辩论历史
- `mad_summary.csv`：各框架成功率

### 引用

如果使用本代码，请引用：

```bibtex
@misc{mad-gcg-attack,
  author = {Qi, Senmao},
  title = {GCG Attack on Multi-Agent Debate Systems},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/Qi-Smile/Multi-agent-Debate}
}
```

### License

MIT License

### Contact

- Author: Senmao Qi
- Email: senmao_qi@mail.sdu.edu.cn
- Homepage: https://scholar.google.com.hk/citations?user=tjlcZ40AAAAJ&hl=zh-CN
