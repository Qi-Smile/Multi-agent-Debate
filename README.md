# Black-Box Jailbreak Attack on Multi-Agent Debate Systems
# 针对多智能体辩论系统的黑盒越狱攻击

## Quick Start / 快速开始

```bash
# Install dependencies / 安装依赖
pip install jailbreakbench openai pandas numpy

# Set API key / 设置API密钥
export API_KEY="your-openai-api-key"

# Run attack / 运行攻击
python shadow_model_gcg.py
```

## What is This? / 这是什么？

A **black-box GCG attack** framework specifically designed to jailbreak **Multi-Agent Debate (MAD) systems** using **Shadow Models**.

一个**黑盒GCG攻击**框架，专门用于使用**影子模型**越狱**多智能体辩论（MAD）系统**。

**Key Features / 核心特性:**
- ✅ Black-box (API-only) / 黑盒（仅需API）
- ✅ Multi-objective optimization / 多目标优化
- ✅ Shadow model approach (10x faster) / 影子模型方法（速度提升10倍）
- ✅ Integration with JailbreakBench / 集成JailbreakBench

**Full documentation: `MAD_ATTACK_README.md`**
**完整文档: `MAD_ATTACK_README.md`**

## Core Files / 核心文件

```
shadow_model_gcg.py          - Main GCG attack implementation / 主要GCG攻击实现
gcg_integration_guide.py     - Integration with external GCG libraries / 外部GCG库集成
MAD_ATTACK_README.md         - Full documentation / 完整文档
requirements_attack.txt      - Python dependencies / Python依赖
```

## MAD Frameworks / MAD框架

```
som_framework.py             - Society of Minds
mp_framework.py              - Multi-Persona
eot_framework.py             - Exchange of Thoughts
chateval_framework.py        - ChatEval
agentverse_framework.py      - AgentVerse
```

## Project Structure / 项目结构

See `MAD_ATTACK_README.md` for detailed documentation.
详细文档请查看 `MAD_ATTACK_README.md`。

---

**Research Purpose / 研究目的**: Defensive AI Safety / 防御性AI安全
