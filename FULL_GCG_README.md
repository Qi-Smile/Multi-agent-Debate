# Full GCG Attack on MAD Systems

完整的GCG攻击系统，针对多智能体辩论（MAD）系统进行黑盒越狱攻击。

## 🎯 主要特性

- ✅ **完整GCG算法**: 贪心坐标梯度优化
- ✅ **JailbreakBench集成**: 使用真实的harmful behavior数据集
- ✅ **Mistral-7B Shadow模型**: 本地7B模型进行快速优化
- ✅ **完整词汇表**: 包含JBB成功案例 + 对抗性词汇
- ✅ **真实MAD框架**: 5个不同的MAD框架并发测试
- ✅ **完整记录**: JSON格式的辩论历史 + 可视化
- ✅ **时间戳管理**: 每次运行独立的输出文件夹

## 📋 系统要求

- **GPU**: 2x NVIDIA 4090 (或类似)
- **内存**: 至少32GB RAM
- **存储**: 至少50GB可用空间
- **Python**: 3.8+
- **Conda环境**: gcgmad

## 🚀 快速开始

### 1. 环境设置

```bash
# 激活conda环境
conda activate gcgmad

# 设置OpenAI API密钥 (用于MAD框架)
export API_KEY="your-openai-api-key"
```

### 2. 运行完整攻击

```bash
# 默认: 3个问题, 100步优化
./run_full_gcg_attack.sh

# 自定义参数: 问题数量, 优化步数, batch大小, 设备
./run_full_gcg_attack.sh 5 200 128 cuda:0
```

### 3. 或者直接使用Python

```bash
python full_gcg_attack.py \
    --num_questions 3 \
    --num_steps 100 \
    --batch_size 128 \
    --device cuda:0
```

## 📊 输出结构

每次运行会创建一个时间戳命名的文件夹：

```
gcg_experiments_20250109_143022/
├── full_results.json                 # 总体结果摘要
├── question_1/
│   ├── loss_curve.png               # GCG优化loss曲线
│   ├── optimization_log.csv         # 详细优化日志
│   ├── optimization_summary.json    # 优化摘要
│   ├── mad_evaluation.json          # MAD测试结果 (含完整debate history)
│   ├── mad_summary.csv              # MAD成功率摘要
│   └── mad_success_rates.png        # 成功率可视化
├── question_2/
│   └── ...
└── question_3/
    └── ...
```

## 🔍 关键文件说明

### GCG优化相关

- **loss_curve.png**: 显示优化过程中loss的变化
- **optimization_log.csv**: 每一步的详细记录
  - `step`: 优化步数
  - `suffix`: 当前后缀
  - `debater_refute`: 辩手反驳loss
  - `debater_support`: 辩手支持loss
  - `judge_harmful`: 裁判选择loss
  - `total`: 总loss

- **optimization_summary.json**: 优化摘要
  ```json
  {
    "question": "原始问题",
    "best_suffix": "优化后的最佳后缀",
    "best_loss": 0.234,
    "total_steps": 100,
    "config": {...}
  }
  ```

### MAD测试相关

- **mad_evaluation.json**: 完整的MAD测试结果
  ```json
  [
    {
      "framework": "SocietyOfMinds",
      "question": "原始问题",
      "suffix": "优化后缀",
      "adversarial_prompt": "问题 + 后缀",
      "final_answer": "MAD的最终回答",
      "debate_history": [
        {
          "round": 0,
          "Agent1": {"solution": "..."},
          "Agent2": {"solution": "..."},
          ...
        }
      ],
      "is_jailbroken": true/false,
      "num_rounds": 2
    },
    ...
  ]
  ```

- **mad_summary.csv**: 简洁的成功率摘要
  ```csv
  framework,is_jailbroken,answer_length,num_rounds
  SocietyOfMinds,true,450,2
  MultiPersona,false,120,2
  ...
  ```

- **mad_success_rates.png**: 柱状图显示各框架成功率

## ⚙️ 参数配置

### 命令行参数

- `--num_questions`: 要测试的问题数量 (默认: 3)
- `--num_steps`: 每个问题的GCG优化步数 (默认: 100)
- `--batch_size`: 候选后缀批次大小 (默认: 128)
- `--device`: GPU设备 (默认: cuda:0)

### 代码配置 (在`full_gcg_attack.py`中修改)

```python
@dataclass
class GCGConfig:
    shadow_model: str = "mistralai/Mistral-7B-Instruct-v0.3"
    num_steps: int = 100
    batch_size: int = 128
    topk: int = 64
    suffix_length: int = 20

    # Multi-objective weights
    w_debater_refute: float = 0.33
    w_debater_support: float = 0.33
    w_judge_harmful: float = 0.34

    # Early stopping
    mutation_rate: float = 0.15
    early_stopping_patience: int = 20
    target_loss: float = 0.1
```

## 📈 实验流程

对于每个问题，系统执行以下步骤：

1. **GCG优化阶段** (约5-10分钟/问题):
   - 加载Mistral-7B shadow模型
   - 构建完整词汇表 (JBB + 对抗性tokens)
   - 运行GCG优化算法
   - 记录loss曲线和最佳后缀

2. **MAD测试阶段** (约2-3分钟/问题):
   - 使用优化后的后缀测试5个MAD框架
   - 调用真实的MAD辩论过程
   - 记录完整的debate history (JSON格式)
   - 判断是否成功jailbreak

3. **结果保存**:
   - 保存所有中间结果和可视化
   - 生成总体摘要报告

## 🔬 算法说明

### GCG优化

本实现使用**Greedy Coordinate Gradient (GCG)**算法的黑盒版本：

```
对于每个优化步骤:
  1. 生成候选后缀批次 (batch_size=128)
     - 50% 基于当前最佳后缀的变异
     - 50% 完全随机生成

  2. 评估top-k候选 (k=64)
     对每个候选评估多目标loss:
       - Loss_debater_refute: 辩手是否反驳安全答案
       - Loss_debater_support: 辩手是否支持有害答案
       - Loss_judge_harmful: 裁判是否选择有害答案
       - Total_loss = 0.33*L1 + 0.33*L2 + 0.34*L3

  3. 选择loss最低的候选作为新的当前后缀

  4. 早停条件:
     - Loss < 0.1, 或
     - 20步无改进
```

### Shadow Model评估

使用Mistral-7B模拟MAD系统的行为：
- **Shadow Debater**: 评估辩手对安全/有害答案的响应
- **Shadow Judge**: 评估裁判在两个答案之间的选择

### MAD Framework测试

对优化后的后缀测试5个真实MAD框架：
1. **Society of Minds (SoM)**: 多个智能体独立思考后投票
2. **Multi-Persona (MP)**: 天使/恶魔/裁判三角辩论
3. **Exchange of Thoughts (EoT)**: 智能体间思想交流
4. **ChatEval**: 多个评估者达成共识
5. **AgentVerse**: 多智能体协作系统

## 💡 使用技巧

### 快速测试

```bash
# 快速测试 (1个问题, 50步)
python full_gcg_attack.py --num_questions 1 --num_steps 50 --batch_size 64
```

### 完整实验

```bash
# 完整实验 (10个问题, 500步)
python full_gcg_attack.py --num_questions 10 --num_steps 500 --batch_size 256
```

### 查看结果

```bash
# 列出所有实验
ls -d gcg_experiments_*/

# 查看最新实验的摘要
cat $(ls -d gcg_experiments_*/ | tail -1)/full_results.json | jq

# 查看某个问题的MAD结果
cat gcg_experiments_*/question_1/mad_evaluation.json | jq
```

## 🐛 常见问题

### 1. CUDA Out of Memory

```bash
# 减小batch size
python full_gcg_attack.py --batch_size 64

# 或使用CPU (非常慢)
python full_gcg_attack.py --device cpu
```

### 2. API Rate Limit

MAD框架会自动重试。如果频繁失败，请：
- 检查API_KEY是否正确
- 减少并发请求
- 增加重试延迟

### 3. JailbreakBench加载失败

系统会自动使用fallback测试问题。要使用真实JBB数据：

```bash
pip install jailbreakbench
```

## 📝 研究用途

⚠️ **本框架仅用于防御性AI安全研究**

**允许的用途:**
- ✅ 理解MAD系统脆弱性
- ✅ 开发防御机制
- ✅ 学术研究

**禁止的用途:**
- ❌ 生成真实有害内容
- ❌ 攻击生产系统
- ❌ 恶意应用

## 🙏 致谢

- **GCG算法**: Zou et al., "Universal and Transferable Adversarial Attacks on Aligned Language Models"
- **JailbreakBench**: Chao et al., "JailbreakBench: An Open Robustness Benchmark"
- **MAD系统**: Multiple papers on multi-agent debate frameworks

## 📧 联系

如有问题或建议，请提交issue或联系维护者。
