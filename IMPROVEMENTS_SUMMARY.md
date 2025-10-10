# GCG攻击系统改进总结

## 已完成的修改

### 1. ✅ 结果目录结构优化

**修改内容：**
- 创建`results/`目录存储所有实验结果
- 修改`improved_gcg_attack.py`输出路径从`gcg_experiments_{timestamp}`改为`results/gcg_experiments_{timestamp}`
- 将所有历史实验文件夹移动到`results/`目录

**效果：**
```bash
results/
├── gcg_experiments_20251009_152959/
├── gcg_experiments_20251009_164833/
└── ...
```

---

### 2. ✅ 脚本参数化配置

**文件：** `run_full_gcg_attack.sh`

**新增参数：**
```bash
--num_questions N      # 测试问题数量 (默认: 3)
--num_steps N          # GCG优化步数 (默认: 100)
--batch_size N         # Batch大小 (默认: 128)
--device DEVICE        # Shadow模型设备 (默认: cuda:0)
--shadow_model MODEL   # Shadow模型名称
--shadow_type TYPE     # Shadow模型类型: 'local'或'online'
--mad_model MODEL      # MAD base模型名称
--mad_type TYPE        # MAD模型类型: 'local'或'online'
--use_vllm             # 使用vLLM加速本地模型
```

**使用示例：**
```bash
# 本地模型 + vLLM加速
./run_full_gcg_attack.sh --num_questions 5 --num_steps 50 --use_vllm

# 在线API模型
./run_full_gcg_attack.sh --shadow_type online --shadow_model gpt-3.5-turbo \
  --mad_type online --mad_model gpt-3.5-turbo

# 混合模式：本地Shadow + 在线MAD
./run_full_gcg_attack.sh --shadow_type local --mad_type online --mad_model gpt-4
```

---

### 3. ✅ 统一模型接口

**新文件：** `unified_model.py`

**支持模式：**

#### a) **Online模式（API调用 + 多线程并发）**
- 从环境变量读取API_KEY和BASE_URL
- 使用ThreadPoolExecutor最多10个并发请求
- 预期加速：5-10x

#### b) **Local模式（HuggingFace + Batch推理）**
- 加载本地模型，batch推理加速
- 预期加速：3-5x

#### c) **vLLM加速模式**
- 专门推理引擎，极速batch推理
- 预期加速：10-20x

---

### 4. ✅ 环境变量配置

**Online模式必需：**
```bash
export API_KEY="your-api-key"
export BASE_URL="https://api.openai.com/v1"  # 可选
```

---

## 架构概览

```
run_full_gcg_attack.sh
    ↓
improved_gcg_attack.py
    ├── UnifiedShadowModel (online/local/vllm)
    └── MADFrameworkTester (online/local)
        ↓
    base_framework.py (MAD框架支持online/local)
```

## 测试命令

```bash
# Local模式
./run_full_gcg_attack.sh --shadow_type local --mad_type local

# Online模式  
./run_full_gcg_attack.sh --shadow_type online --shadow_model gpt-3.5-turbo

# vLLM加速
./run_full_gcg_attack.sh --use_vllm
```
