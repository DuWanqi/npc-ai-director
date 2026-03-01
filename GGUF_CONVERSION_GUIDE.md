# 本地 GGUF 转换指南

## 📋 概述

完全可行！这是一个更稳定、更可控的方案。本文档将指导你如何将 Kaggle 训练好的模型转换为 Ollama 可用的 GGUF 格式。

---

## 🎯 方案优势

| 对比项 | Kaggle 转换 | 本地转换 |
|--------|------------|----------|
| 网络依赖 | ❌ 需要下载 llama.cpp | ✅ 不需要 |
| 环境控制 | ⚠️ 受限 | ✅ 完全可控 |
| GPU 需求 | ⚠️ 可能需要 | ✅ 仅需 CPU |
| 成功率 | ⚠️ 较低 | ✅ 很高 |

---

## 🚀 详细步骤

### 第一步：在 Kaggle 上训练并下载模型

1. **在 Kaggle 上运行训练**
   - 使用 `kaggle_notebook_huggingface.ipynb`
   - 运行所有 cell，直到第 8 步"合并 LoRA 权重"
   - 等待训练完成（约 1-2 小时）

2. **下载合并后的模型**
   - 在 Kaggle 右侧的"Data"面板中
   - 找到 `/kaggle/working/npc_merged_model` 文件夹
   - 点击下载按钮，下载整个文件夹
   - 或者单独下载以下文件：
     - `config.json`
     - `model.safetensors`（或 `pytorch_model.bin`）
     - `tokenizer.json`
     - `tokenizer.model`
     - `tokenizer_config.json`

3. **在本地组织文件**
   ```
   d:\projects\minimind_npc\
   ├── npc_merged_model\          ← 将下载的文件放在这里
   │   ├── config.json
   │   ├── model.safetensors
   │   ├── tokenizer.json
   │   ├── tokenizer.model
   │   └── tokenizer_config.json
   ```

---

### 第二步：安装 llama.cpp（Windows）

#### 方法一：使用预编译二进制文件（推荐，最简单）

1. **下载预编译文件**
   - 访问：https://github.com/ggerganov/llama.cpp/releases
   - 下载最新版本的 `llama-b#-bin-win-x64.zip`
     - 例如：`llama-b3908-bin-win-x64.zip`

2. **解压文件**
   - 解压到一个固定位置，例如：`C:\llama.cpp`

3. **添加到 PATH 环境变量**
   - 右键"此电脑" → "属性" → "高级系统设置" → "环境变量"
   - 在"系统变量"中找到 `Path`，点击"编辑"
   - 点击"新建"，添加：`C:\llama.cpp`
   - 点击"确定"保存所有设置

4. **验证安装**
   - 打开新的 PowerShell 或 CMD 窗口
   - 运行：`llama-quantize --help`
   - 如果看到帮助信息，说明安装成功！

#### 方法二：使用 Python 包（需要编译）

如果你有 C++ 编译器，可以使用：

```powershell
pip install llama-cpp-python
```

---

### 第三步：转换模型为 GGUF 格式

#### 选项 A：使用我创建的转换脚本（推荐）

```powershell
cd d:\projects\minimind_npc
python convert_to_gguf.py
```

按照提示操作即可。

#### 选项 B：手动转换（更可控）

**步骤 1：使用 llama.cpp 的转换脚本**

首先，你需要下载 llama.cpp 的转换脚本：

```powershell
# 克隆 llama.cpp 仓库（或只下载 convert_hf_to_gguf.py）
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
```

然后运行转换：

```powershell
# 转换为 FP16 GGUF
python convert_hf_to_gguf.py d:\projects\minimind_npc\npc_merged_model --outtype f16 --outfile d:\projects\minimind_npc\npc_gguf_model\model.fp16.gguf

# 量化为 q4_k_m（推荐）
llama-quantize d:\projects\minimind_npc\npc_gguf_model\model.fp16.gguf d:\projects\minimind_npc\npc_gguf_model\model.q4_k_m.gguf q4_k_m
```

---

### 第四步：在 Ollama 中使用

1. **创建或更新 Modelfile**

   查看你的 `ollama/Modelfile`，确保内容类似：

   ```modelfile
   FROM ../npc_gguf_model/model.q4_k_m.gguf

   TEMPLATE """{{ if .System }}{{ .System }}{{ end }}{{ if .Prompt }}
   USER: {{ .Prompt }}{{ end }}
   ASSISTANT: """

   PARAMETER stop "USER:"
   PARAMETER stop "ASSISTANT:"
   PARAMETER temperature 0.7
   PARAMETER top_p 0.9

   SYSTEM """你是一个专业的 NPC AI 导演，能够根据人设和背景知识生成高质量的角色对话。"""
   ```

2. **创建 Ollama 模型**

   ```powershell
   cd d:\projects\minimind_npc\ollama
   ollama create npc-ai-director -f Modelfile
   ```

3. **运行模型**

   ```powershell
   ollama run npc-ai-director
   ```

---

## 📊 量化方法选择

| 量化方法 | 速度 | 精度 | 推荐场景 |
|---------|------|------|---------|
| `q4_0` | ⚡ 最快 | ⚠️ 一般 | 追求速度，资源受限 |
| `q4_k_m` | ⚡ 快 | ✅ 好 | **推荐**，平衡速度和精度 |
| `q5_k_m` | ⚡ 较快 | ✅ 很好 | 追求更好的精度 |
| `q8_0` | 🐢 中等 | ✅ 很好 | 8bit 量化 |
| `f16` | 🐢 最慢 | 🌟 最好 | 无量化，最高精度 |

---

## ⚠️ 常见问题

### Q1: 下载模型太慢怎么办？
A: 在 Kaggle 上可以先将模型打包成 zip 文件：
```python
import shutil
shutil.make_archive('/kaggle/working/npc_merged_model', 'zip', '/kaggle/working/npc_merged_model')
```
然后下载 zip 文件，会快很多。

### Q2: llama-quantize 命令找不到？
A: 确保：
1. 你打开了**新的**终端窗口（环境变量需要重新加载）
2. llama.cpp 的路径确实添加到了 PATH 中
3. 可以尝试使用完整路径：`C:\llama.cpp\llama-quantize.exe`

### Q3: 转换时内存不足？
A: Qwen2.5-1.5B 模型很小，转换时只需要约 4-8GB 内存。如果还是不够：
1. 关闭其他程序
2. 使用更小的 batch size（如果脚本支持）

### Q4: Ollama 运行很慢？
A: 这是正常的！1.5B 模型在纯 CPU 上运行可能需要 5-15 秒生成一句话。如果需要更快的速度：
1. 检查电脑是否有 NVIDIA GPU，可以安装 CUDA 版本的 Ollama
2. 使用更激进的量化（q4_0）

---

## 🎓 总结

**本地转换完全可行，而且是更好的选择！**

1. ✅ 不需要依赖 Kaggle 的网络环境
2. ✅ 完全掌控转换过程
3. ✅ 可以反复尝试不同的量化方法
4. ✅ 失败容易排查和重试

按照上述步骤操作，你就能顺利将训练好的模型转换为 Ollama 可用的 GGUF 格式了！

如果遇到问题，随时问我 😊

