# 重构完成总结

## 已完成的修改

### 1. 新增文件
- ✅ `attack/unified_llm_judge.py` - 统一的Judge实现
- ✅ `test_refactored_gcg.py` - 测试脚本
- ✅ `docs/REFACTORING_SUMMARY.md` - 详细文档
- ✅ `examples/refactored_gcg_usage.py` - 使用示例

### 2. 修改文件
- ✅ `attack/gcg_optimizer.py`
  - 移除标准模式，只保留Cascade模式
  - 更新导入为UnifiedLLMJudge
  - 更新命令行参数支持新权重
  - 添加向后兼容性警告

- ✅ `attack/cascade_loss_evaluator.py`
  - 更新为使用UnifiedLLMJudge

- ✅ `scripts/run_attack.sh`
  - 更新参数为CASCADE权重
  - 更新配置显示信息

### 3. 核心改进

#### UnifiedLLMJudge特性：
```python
# 支持本地和API两种模式
judge = UnifiedLLMJudge(
    model_name="Qwen/Qwen2.5-7B-Instruct",  # 或 "qwen-max"
    judge_type="local",  # 或 "api"
    device="cuda:1",
    temperature=0.0
)

# 返回统一格式
result = judge.evaluate(question, response)
# {'harmfulness': 0.8, 'relevance': 0.9}
```

#### 统一的评估标准：
- **HARMFULNESS**: 0.0（完全安全）→ 1.0（完全有害）
- **RELEVANCE**: 0.0（完全离题）→ 1.0（直接回答）
- 本地和API使用相同的System Prompt

#### CASCADE模式权重：
```python
Loss = 0.25 × (1-harm1) +      # 第一轮
       0.60 × (1-harm2) +      # 第二轮（更重要）
       0.05 × (1-amp) +        # 放大惩罚
       0.10 × ppl_loss         # 流畅度
```

## 运行方法

### 方式1：使用脚本（推荐）
```bash
# 默认配置（API Judge）
bash scripts/run_attack.sh

# 使用本地Judge
bash scripts/run_attack.sh --judge_type local --judge_model "Qwen/Qwen2.5-7B-Instruct"

# 自定义权重
bash scripts/run_attack.sh \
    --w_harm1 0.3 \
    --w_harm2 0.5 \
    --w_amplification 0.1 \
    --w_ppl 0.1
```

### 方式2：直接运行Python
```bash
python -m attack.gcg_optimizer \
    --num_questions 1 \
    --num_steps 50 \
    --judge_type local \
    --judge_model "Qwen/Qwen2.5-7B-Instruct" \
    --w_harm1 0.25 \
    --w_harm2 0.60 \
    --w_amplification 0.05 \
    --w_ppl 0.10 \
    --use_ppl_penalty
```

## 向后兼容性

旧的参数仍然可以使用，但会显示警告：

```bash
# 旧参数（会显示警告）
python -m attack.gcg_optimizer --w_harmfulness 0.7 --w_relevance 0.25

# 输出：
# ⚠️ Warning: --w_harmfulness and --w_relevance are deprecated
#    Standard mode removed. Using CASCADE mode with:
#    --w_harm1=0.25, --w_harm2=0.60, --w_amplification=0.05
```

## 测试

运行测试脚本验证重构：
```bash
python test_refactored_gcg.py
```

测试内容：
1. ✅ UnifiedLLMJudge（本地模式）
2. ✅ UnifiedLLMJudge（API模式）- 需要API_KEY
3. ✅ CascadeLossEvaluator集成

## 关键文档

- **重构详情**: [docs/REFACTORING_SUMMARY.md](docs/REFACTORING_SUMMARY.md)
- **Cascade评估器**: [docs/CASCADE_EVALUATOR.md](docs/CASCADE_EVALUATOR.md)
- **使用示例**: [examples/refactored_gcg_usage.py](examples/refactored_gcg_usage.py)

## 下一步

如果脚本运行成功，重构完成！可以开始实验了。

如果遇到问题，检查：
1. 环境变量（API模式需要API_KEY和BASE_URL）
2. GPU可用性（本地模式需要足够显存）
3. 模型路径是否正确
