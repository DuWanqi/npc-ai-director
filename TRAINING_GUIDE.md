# NPC AI 导演系统 - 训练部署完整指南

## 项目概述
基于 Qwen2.5-1.5B-Instruct 模型，使用 QLoRA 技术在 Kaggle 免费 GPU 上微调，最终部署到本地 Ollama 的 NPC 对话生成系统。

---

## 一、成功经验

### 1. 模型选择 ✅
- **基础模型**: Qwen2.5-1.5B-Instruct
- **原因**: 
  - 中文能力强，适合中文 NPC 对话
  - 1.5B 参数在 Kaggle T4 (16GB) 上可训练
  - 支持工具调用格式 (JSON 输出)
  - 社区支持好，文档完善

### 2. 训练方案 ✅
- **方法**: HuggingFace Transformers + PEFT (QLoRA)
- **配置**:
  ```python
  # LoRA 配置
  r=8, lora_alpha=16
  target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
  
  # 训练参数
  per_device_train_batch_size=1
  gradient_accumulation_steps=8
  num_train_epochs=3
  learning_rate=2e-4
  fp16=True
  gradient_checkpointing=True
  ```

### 3. 数据集构建 ✅
- **格式**: 结构化 JSON，包含 instruction/input/knowledge/output
- **规模**: 800 条样本覆盖游戏/电影/动漫/文学/推理角色
- **关键**: output 必须包含 tool_call 字段，保持格式一致

### 4. 模型转换 ✅
- **工具**: llama.cpp 官方工具 (convert_hf_to_gguf.py + llama-quantize)
- **流程**: FP16 → Q4_K_M 量化
- **结果**: 2.88GB → 0.92GB，适合 CPU 部署

### 5. 部署方案 ✅
- **平台**: Ollama
- **优势**: 本地运行，无需 GPU，API 接口友好
- **配置**: num_ctx=512 (减少内存占用)

---

## 二、失败经验与避坑指南

### ❌ 坑 1: Unsloth 兼容性问题
**问题**: Unsloth 在 Kaggle 上安装失败，Torch 版本冲突
**解决**: 改用纯 HuggingFace 方案
**教训**: 优先使用稳定成熟的工具链

### ❌ 坑 2: 数据集格式不一致
**问题**: 部分数据缺少 tool_call 字段导致训练报错
**解决**: 编写 auto_fix_dataset.py 自动修复
**教训**: 训练前必须验证数据格式完整性

### ❌ 坑 3: Kaggle 网络配置
**问题**: 未开启 Internet 导致无法下载依赖
**解决**: 在 Kaggle Notebook 设置中启用 Internet
**教训**: 检查环境配置再开始训练

### ❌ 坑 4: 显存溢出 (OOM)
**问题**: batch_size=2 时显存不足
**解决**: 
- 降低 batch_size 到 1
- 启用 gradient_checkpointing
- 使用 gradient_accumulation_steps=8
**教训**: 保守配置，逐步调优

### ❌ 坑 5: 自定义 GGUF 格式错误
**问题**: 纯 Python 生成的 GGUF 文件格式不正确，Ollama 无法解析
**解决**: 使用 llama.cpp 官方工具转换
**教训**: 不要自己造轮子，用官方工具

### ❌ 坑 6: Ollama 权限问题
**问题**: Windows 下 Ollama 文件被锁定，无法创建模型
**解决**: 
- 完全关闭 Ollama 进程
- 删除手动部署的错误文件
- 使用标准 `ollama create` 命令
**教训**: 确保服务完全停止再操作

### ❌ 坑 7: TRL 库版本兼容性
**问题**: SFTTrainer API 参数变更导致报错
**解决**: 移除 dataset_text_field 等废弃参数
**教训**: 及时查看官方文档，关注 API 变更

---

## 三、标准操作流程 (SOP)

### 阶段 1: 数据准备
1. 构建 JSON 数据集，确保每条记录格式一致
2. 验证数据完整性 (检查必需字段)
3. 上传到 Kaggle Dataset

### 阶段 2: Kaggle 训练
1. 创建 Notebook，选择 GPU T4 x2
2. 启用 Internet 和 GPU
3. 安装依赖: transformers, peft, trl, accelerate
4. 运行训练脚本
5. 下载合并后的模型

### 阶段 3: 模型转换
1. 下载 llama.cpp 工具
2. 转换为 FP16 GGUF
3. 量化为 Q4_K_M
4. 验证文件完整性

### 阶段 4: Ollama 部署
1. 编写 Modelfile
2. 确保 Ollama 服务停止
3. 运行 `ollama create`
4. 测试运行

---

## 四、关键配置参数

### 训练参数
```python
model_name = "unsloth/Qwen2.5-1.5B-Instruct"
max_seq_length = 2048
dtype = torch.float16

# LoRA
r = 8
lora_alpha = 16
lora_dropout = 0.05

# Training
batch_size = 1
gradient_accumulation_steps = 8
epochs = 3
learning_rate = 2e-4
warmup_ratio = 0.1
```

### 量化参数
```bash
# FP16 转换
convert_hf_to_gguf.py model_dir --outtype f16 --outfile model-fp16.gguf

# Q4_K_M 量化
llama-quantize model-fp16.gguf model-q4_k_m.gguf Q4_K_M
```

### Ollama 配置
```dockerfile
FROM ./model-q4_k_m.gguf
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_ctx 512
```

---

## 五、资源需求

| 阶段 | CPU | GPU | 内存 | 存储 |
|------|-----|-----|------|------|
| 训练 | - | 16GB+ | 16GB+ | 10GB+ |
| 转换 | 任意 | - | 8GB+ | 5GB+ |
| 部署 | 任意 | - | 4GB+ | 1GB+ |

---

## 六、下次训练检查清单

- [ ] 数据集格式验证通过
- [ ] Kaggle Internet 已开启
- [ ] GPU 已启用
- [ ] 依赖版本正确
- [ ] 显存配置保守
- [ ] 使用官方转换工具
- [ ] Ollama 服务已停止

---

*文档版本: v1.0*
*创建日期: 2026-02-20*
