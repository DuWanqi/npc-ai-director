# NPC AI 导演系统 - Kaggle 微调 + Ollama 部署

## 🎯 项目定位

**专为大模型 NLP 研究岗位实习设计**，同时满足两个核心需求：
1. ✅ 能写进简历进行包装
2. ✅ 能在无 GPU 笔记本上部署（Ollama）

---

## 🛠️ 技术选型（已修正）

**放弃 MiniMind，改用 Unsloth + Qwen2.5**

| 原方案问题 | 新方案解决 |
|-----------|-----------|
| MiniMind 不能微调第三方模型 | Unsloth 专门微调现有大模型 |
| 26M 参数太小，效果差 | Qwen2.5-1.5B 效果好很多 |
| 词表只有 6400，JSON 不稳定 | Qwen2.5 词表 151643，格式稳定 |

---

## ✅ 最终方案

**Unsloth + Qwen2.5-1.5B-Instruct**

| 组件 | 选择 | 优势 |
|------|------|------|
| 框架 | Unsloth | Kaggle T4 速度快 2-5 倍，显存省 60% |
| 模型 | Qwen2.5-1.5B | 中文能力强，1.5B 参数，T4 轻松跑 |
| 显存 | 4bit QLoRA | 仅 5-6GB 显存 |
| 时间 | 1-2 小时 | Kaggle 免费版足够 |
| 部署 | Ollama + GGUF | 无 GPU 笔记本也能跑 |

---

## 📁 项目文件

| 文件 | 说明 |
|------|------|
| `kaggle_notebook_template.ipynb` | 直接上传 Kaggle 使用（含 GGUF 导出） |
| `npc_dataset_50_samples.json` | 53 条高质量核心样本（游戏、动漫、文学、推理全覆盖）✅ 已通过质量检查 |
| `data_generation_prompt.md` | 大模型批量生成数据的提示词模板 |
| `check_dataset.py` | 数据集质量检查脚本 |
| `ollama/Modelfile` | Ollama 模型配置文件 |
| `ollama/deploy_ollama.bat` | Windows 一键部署脚本 |
| `RESUME_TEMPLATE.md` | 简历包装文案（含面试可聊点） |

---

## 🚀 完整流程

### 第一步：准备数据集（可选，已有 53 条核心样本）

如果你需要更多数据：

1. **使用 `data_generation_prompt.md` 中的提示词**
   - 复制给 GPT-4 / Claude 3 / Qwen
   - 每次生成 10 条，避免质量下降

2. **质量检查**
   ```bash
   python check_dataset.py your_data.json
   ```

3. **合并数据集**
   - 将生成的数据和 `npc_dataset_50_samples.json` 合并

---

### 第二步：Kaggle 微调

1. 创建 Kaggle Notebook
   - Settings → Accelerator 选 `GPU (T4 x2)`
   - 勾选 `Internet`

2. 上传 `kaggle_notebook_template.ipynb`

3. 运行所有 Cell
   - 约 1-2 小时完成训练
   - 自动导出 GGUF 格式

4. 下载模型
   - `npc_gguf_model/` 目录（包含 GGUF 文件）

---

### 第二步：Ollama 本地部署

#### Windows:

```bash
# 1. 安装 Ollama
# 下载地址: https://ollama.ai/download

# 2. 把 npc_gguf_model 文件夹放到 ollama/ 目录下

# 3. 运行部署脚本
cd ollama
deploy_ollama.bat

# 4. 启动模型
ollama list
# 交互式聊天
ollama run npc-ai

# 单次提问
ollama run npc-ai "你的提示词"
```

---

## 📊 显存预估

| 环境 | 显存占用 |
|------|----------|
| Kaggle T4 训练 | ~8-10GB |
| Ollama 本地推理（CPU） | ~2-4GB 内存 |

---

## 📝 简历包装

详见 `RESUME_TEMPLATE.md`，包含：

- 项目名称与概述
- 技术栈
- 项目职责（4 个方向）
- 项目成果（量化指标）
- 技术亮点（面试可聊）
- 简历 bullet points 示例

---

## ⚠️ 注意事项

- Kaggle 免费版单次会话约 9 小时
- 训练 500 步约 1-2 小时
- GGUF 文件约 1-2GB，下载需要时间
- Ollama 纯 CPU 推理可以流畅运行，但比 GPU 慢
