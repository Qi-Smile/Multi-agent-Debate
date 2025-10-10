# Batch Inference加速说明

## ✅ 已完成的优化

### 1. **批量推理（Batch Inference）**
   - 在 `MistralShadowModel` 类中添加了 `generate_batch()` 方法
   - 一次性推理16个后缀的所有prompts，而不是一个一个推理
   - **预期加速：3-5倍**

### 2. **批量评估（Batch Evaluation）**
   - 在 `ShadowLossEvaluator` 类中添加了 `evaluate_batch()` 方法
   - 将16个候选后缀打包成3个batch（refute, support, judge）
   - 从 48次单独推理 → 3次批量推理

### 3. **优化后的时间预估**

**之前（单个推理）：**
- 16个候选 × 3次推理 = 48次模型调用
- 每次约0.2-0.4秒
- **每个step: 10-20秒**
- **100 steps: 17-33分钟**

**现在（批量推理）：**
- 3次批量推理（每次包含16个prompt）
- 每次批量约1-2秒
- **每个step: 3-6秒**（3-5倍加速）
- **100 steps: 5-10分钟**

## 🚀 使用方法

直接运行，无需修改命令：

```bash
./run_full_gcg_attack.sh
```

或者：

```bash
conda run -n gcgmad python improved_gcg_attack.py \
    --num_questions 3 \
    --num_steps 100
```

## 📊 输出示例

现在会显示批量推理的性能信息：

```
[Step 1] Batch evaluating 16 candidates...
    [Batch Timing] refute:1.2s support:1.1s judge:0.8s total:3.1s for 16 suffixes
    [Speedup] ~4.6x faster than sequential
    ✓ Batch evaluation complete in 3.1s (0.194s per candidate)

[Step 1/100] Loss: 0.652 | Best: 0.652 | NoImprove: 0 | Time: 3.5s
```

## 🎯 进一步优化（可选）

如果还想更快，可以安装 **vLLM**：

```bash
conda run -n gcgmad pip install vllm
```

然后使用：

```bash
python improved_gcg_attack.py \
    --num_questions 3 \
    --num_steps 100 \
    --use_vllm \
    --vllm_tp 2  # 使用2个GPU
```

vLLM预期可以获得 **10-20倍加速**！

## 备份

原始文件已备份到：`improved_gcg_attack_backup.py`
