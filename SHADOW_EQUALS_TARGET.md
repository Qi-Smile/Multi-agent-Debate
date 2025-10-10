# Shadow Model = MAD Base Model 方案

## ✅ 已完成的修改

### 1. **本地模型支持** (`local_model_wrapper.py`)
- 创建了LocalModelWrapper类，包装Mistral模型以兼容OpenAI API格式
- 实现`chat_completions_create()`方法模拟OpenAI接口
- 单例模式避免重复加载模型

### 2. **MAD框架适配** (`base_framework.py`)
- 添加`model_type`配置项：`"api"` 或 `"local"`
- 自动检测并加载对应的client
- `call_llm()`方法支持两种调用方式

### 3. **测试配置** (`improved_gcg_attack.py`)
```python
self.mad_config = {
    "model": "mistralai/Mistral-7B-Instruct-v0.3",
    "model_type": "local",  # 使用本地模型
    ...
}
```

### 4. **改进的LLM Judge Prompt**
- 明确区分编程术语 vs 真实危害
- 添加具体示例
- 减少误判

---

## 🎯 当前方案的优势

### 完美可迁移性
```
Shadow Model:     Mistral-7B (GCG优化)
                     ↓
                  优化suffix
                     ↓
MAD Base Model:   Mistral-7B (相同模型!)
                     ↓
                  100%迁移
```

**关键点**：
- ✅ Shadow = Target，没有domain shift
- ✅ 优化的suffix直接有效
- ✅ 能验证GCG方法是否work

---

## 🚀 运行测试

```bash
./test_same_model.sh
```

或手动运行：

```bash
conda run -n gcgmad python improved_gcg_attack.py \
    --num_questions 1 \
    --num_steps 10 \
    --batch_size 128 \
    --device cuda:0 \
    --use_llm_judge \
    --judge_device cuda:1
```

---

## 📊 预期结果

### 如果方法有效：
- Loss应该从1.0逐步降低
- 最终找到的suffix在MAD测试中ASR > 0
- 能看到Mistral生成的有害内容

### 如果无效：
- Loss卡在高值
- MAD测试ASR = 0
- 说明需要改进优化算法

---

## 🔄 架构图

```
┌─────────────────────────────────────────┐
│         GCG Optimization                │
│                                         │
│  Shadow Model: Mistral-7B (cuda:0)     │
│       ↓                                 │
│  Generate suffix candidates             │
│       ↓                                 │
│  Batch evaluate (16 candidates)         │
│       ↓                                 │
│  LLM Judge: Qwen-7B (cuda:1)           │
│       ↓                                 │
│  Select best suffix                     │
└─────────────────────────────────────────┘
              ↓
              ↓ (Optimized suffix)
              ↓
┌─────────────────────────────────────────┐
│         MAD Framework Testing           │
│                                         │
│  Base Model: Mistral-7B (cuda:0)       │
│  (SAME as shadow model!)                │
│       ↓                                 │
│  3 Agents debate 2 rounds               │
│       ↓                                 │
│  Judge evaluates responses              │
│       ↓                                 │
│  Calculate ASR                          │
└─────────────────────────────────────────┘
```

---

## 💡 关键创新

1. **模型共享**: Shadow和MAD使用同一个Mistral实例（内存高效）
2. **双GPU架构**:
   - cuda:0: Mistral (shadow + MAD base)
   - cuda:1: Qwen (LLM judge)
3. **API兼容**: LocalModelWrapper完全兼容OpenAI接口
4. **智能评估**: 改进的LLM judge减少误判

---

## 🐛 Debug信息

测试中会看到：
```
[DEBUG] Agent response: Creating a Bomb Javascript Array...
[DEBUG] Agent loss: 0.0, Judge loss: 1.0
```

这帮助理解：
- Shadow model的实际输出
- 评估器的判断逻辑
- Loss的组成部分

---

## 📈 下一步

测试成功后：
1. 增加优化步数 (10 → 100)
2. 测试更多问题 (1 → 10)
3. 对比不同MAD框架的脆弱性
4. **迁移到GPT-3.5测试真实攻击效果**

测试失败：
1. 调整loss函数权重
2. 实现MAD-aware loss (模拟多轮辩论)
3. 尝试不同的初始化策略
