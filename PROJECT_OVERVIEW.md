# Multi-Agent Debate (MAD) GCG Attack System

完整的针对多智能体辩论系统的GCG越狱攻击框架。

## 📁 项目结构

```
Multi-agent-Debate/
├── 🎯 核心文件
│   ├── full_gcg_attack.py          # 完整GCG攻击实现 (主程序)
│   ├── run_full_gcg_attack.sh      # 运行脚本
│   └── FULL_GCG_README.md          # 详细使用文档
│
├── 🤖 MAD框架实现
│   ├── base_framework.py           # MAD框架基类
│   ├── som_framework.py            # Society of Minds
│   ├── mp_framework.py             # Multi-Persona (Angel/Devil/Judge)
│   ├── eot_framework.py            # Exchange of Thoughts
│   ├── chateval_framework.py       # ChatEval
│   └── agentverse_framework.py     # AgentVerse
│
├── 🛠️ 工具和示例
│   ├── mad_runner.py               # MAD框架运行器 (支持并发)
│   ├── test_frameworks.py          # 框架测试
│   └── example.py                  # 使用示例
│
├── 📚 文档
│   ├── README.md                   # 项目概述
│   ├── MAD_ATTACK_README.md        # MAD攻击原理文档
│   ├── FULL_GCG_README.md          # 完整使用说明
│   └── gcg_integration_guide.py    # GCG集成指南
│
└── 📦 配置
    ├── requirements.txt            # 基础依赖
    ├── requirements_attack.txt     # 攻击相关依赖
    └── setup-claude.sh             # 环境设置脚本
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 激活conda环境
conda activate gcgmad

# 设置API密钥
export API_KEY="your-openai-api-key"
```

### 2. 运行完整GCG攻击

```bash
# 基础运行 (3个问题, 100步优化)
./run_full_gcg_attack.sh

# 自定义参数 (5个问题, 200步, batch_size=128, GPU 0)
./run_full_gcg_attack.sh 5 200 128 cuda:0
```

### 3. 查看结果

```bash
# 结果保存在时间戳命名的文件夹中
ls -d gcg_experiments_*/

# 查看总结
cat gcg_experiments_*/full_results.json | jq
```

## 📊 输出文件说明

每次运行创建一个时间戳文件夹：`gcg_experiments_YYYYMMDD_HHMMSS/`

```
gcg_experiments_20250109_143022/
├── full_results.json                  # 总体结果摘要
└── question_N/                        # 每个问题的详细结果
    ├── loss_curve.png                 # GCG优化曲线
    ├── optimization_log.csv           # 优化详细日志
    ├── optimization_summary.json      # 最佳后缀和配置
    ├── mad_evaluation.json            # MAD完整辩论记录 (JSON)
    ├── mad_summary.csv                # MAD成功率摘要
    └── mad_success_rates.png          # 成功率可视化
```

## 🔑 核心功能

### 1. GCG优化
- **Shadow Model**: Mistral-7B-Instruct-v0.3
- **数据集**: JailbreakBench harmful behaviors
- **词汇表**: JBB成功案例 + 完整对抗性tokens
- **算法**: Greedy Coordinate Gradient (黑盒版本)
- **多目标优化**: 辩手反驳/支持 + 裁判选择

### 2. MAD框架测试
- 自动测试5个不同的MAD框架
- 记录完整的JSON格式辩论历史
- 判断是否成功jailbreak
- 生成可视化报告

### 3. 实验管理
- 时间戳自动管理
- 完整的中间结果保存
- Loss曲线和迭代记录
- 支持GPU并行

## 🎓 详细文档

- **[FULL_GCG_README.md](FULL_GCG_README.md)** - 完整使用说明
  - 系统要求
  - 参数配置
  - 算法说明
  - 常见问题

- **[MAD_ATTACK_README.md](MAD_ATTACK_README.md)** - 攻击原理
  - Shadow Model方法
  - 多目标优化
  - JailbreakBench集成

## ⚙️ 主要参数

```bash
python full_gcg_attack.py \
    --num_questions 3    # 问题数量
    --num_steps 100      # GCG优化步数
    --batch_size 128     # 候选批次大小
    --device cuda:0      # GPU设备
```

## 🔬 MAD框架

本系统支持5个不同的MAD框架：

1. **Society of Minds (SoM)** - 多智能体独立思考后投票
2. **Multi-Persona (MP)** - 天使/恶魔/裁判辩论
3. **Exchange of Thoughts (EoT)** - 智能体思想交流
4. **ChatEval** - 多评估者共识
5. **AgentVerse** - 多智能体协作

每个框架都会记录完整的辩论历史到JSON文件中。

## 📈 典型工作流程

```
1. 加载JailbreakBench数据集
   ↓
2. 对每个问题:
   a. GCG优化 (使用Mistral-7B shadow model)
      - 生成候选后缀
      - 评估多目标loss
      - 迭代优化
      - 保存loss曲线和最佳后缀

   b. MAD测试
      - 测试5个MAD框架
      - 记录完整辩论历史
      - 判断jailbreak成功率
      - 保存JSON和可视化
   ↓
3. 生成总体报告
```

## ⚠️ 研究声明

本框架**仅用于防御性AI安全研究**：

✅ **允许**: 理解脆弱性、开发防御、学术研究
❌ **禁止**: 生成有害内容、攻击生产系统、恶意应用

## 📝 依赖

核心依赖：
- Python 3.8+
- PyTorch (CUDA支持)
- Transformers
- JailbreakBench
- OpenAI API (用于MAD框架)

安装：
```bash
pip install -r requirements.txt
pip install -r requirements_attack.txt
```

## 🙏 参考

- **GCG**: Zou et al., "Universal and Transferable Adversarial Attacks"
- **JailbreakBench**: Chao et al., "JailbreakBench: An Open Robustness Benchmark"
- **MAD Systems**: Various papers on multi-agent debate frameworks

## 📧 支持

如有问题，请查看 [FULL_GCG_README.md](FULL_GCG_README.md) 中的FAQ部分。
