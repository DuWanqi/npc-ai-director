# NPC AI 导演系统

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License">
  <img src="https://img.shields.io/badge/Framework-Ollama-orange.svg" alt="Ollama">
</p>

一个**端云协同**的AI NPC对话系统，让游戏中的NPC能像真人一样扮演角色、推动剧情、记住玩家。

## ✨ 核心特性

- 🎭 **角色扮演**：基于微调模型的深度角色扮演，支持多种风格（古风/恐怖/二次元等）
- 🧠 **智能记忆**：三层记忆系统（短期/中期/长期），NPC能记住与玩家的互动
- 🎬 **导演系统**：剧本分发机制，精确控制NPC行为和剧情走向
- ⚡ **端云协同**：本地Ollama模型 + 云端API智能切换，平衡成本与性能
- 🔧 **模型微调**：完整的QLoRA微调流程，支持DPO强化学习

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                      玩家交互层                               │
│                    (demo.py / 游戏客户端)                      │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                      NPC Agent                               │
│              ┌─────────────────────┐                        │
│              │   角色状态管理       │                        │
│              │   - 情绪状态         │                        │
│              │   - 位置信息         │                        │
│              └─────────────────────┘                        │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
┌───────▼──────┐ ┌────▼─────┐ ┌──────▼───────┐
│   导演系统    │ │  记忆系统  │ │  LLM管理器   │
│  (Director)  │ │ (Memory) │ │(LLMManager) │
└───────┬──────┘ └────┬─────┘ └──────┬───────┘
        │             │              │
┌───────▼─────────────▼──────────────▼───────┐
│              模型层                          │
│  ┌──────────────┐    ┌──────────────────┐  │
│  │  本地Ollama   │    │   云端API         │  │
│  │  (npc-ai)    │◄──►│ (Gemini/GLM)     │  │
│  └──────────────┘    └──────────────────┘  │
└─────────────────────────────────────────────┘
```

---

## 🚀 快速开始

### 环境要求

- Python 3.8+
- Ollama（本地模型部署）
- 8GB+ 内存

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置Ollama模型

确保Ollama已安装并运行：

```bash
# 检查Ollama是否运行
ollama list

# 如果没有npc-ai模型，需要先从HuggingFace下载并导入
# 详见下方"模型部署"章节
```

### 3. 配置API密钥（可选）

复制环境变量模板：

```bash
cp .env.example .env
```

编辑 `.env` 文件，添加你的API密钥：

```env
GEMINI_API_KEY=your_gemini_api_key_here
GLM_API_KEY=your_glm_api_key_here
```

### 4. 运行Demo

```bash
python demo.py
```

你将与NPC"李白"进行对话：

```
============================================================
开始与 李白 对话
输入 /help 查看可用命令，/exit 退出
============================================================

你: 你好，李白

[李白] 思考中...

哈哈，有朋自远方来，不亦乐乎？来，先饮一杯！

[系统] 模型: local:npc-ai | 耗时: 3.2s | 记忆: 0条
```

---

## 📁 项目结构

```
minimind_npc/
├── agents/                 # NPC Agent模块
│   ├── __init__.py
│   └── npc_agent.py       # NPC对话逻辑
├── director/              # 导演系统
│   ├── __init__.py
│   └── director.py        # 剧本管理和NPC调度
├── memory/                # 记忆系统
│   ├── __init__.py
│   └── memory_manager.py  # JSON记忆管理
├── models/                # 模型管理
│   ├── __init__.py
│   ├── llm_manager.py     # LLM管理器（端云切换）
│   └── gguf/             # GGUF转换工具
├── characters/            # 角色配置
│   └── libai.json        # 李白角色配置
├── scripts/               # 剧本配置
│   └── default_scene.json # 默认场景剧本
├── memory_storage/        # 记忆存储目录
├── ollama/               # Ollama部署配置
│   ├── Modelfile
│   └── deploy_ollama.bat
├── demo.py               # 交互式Demo
├── config.yaml           # 系统配置
├── requirements.txt      # 依赖列表
└── README.md            # 项目文档
```

---

## 🎭 模型微调

### 训练流程

1. **准备数据集**：`npc_dataset_50_samples.json`
2. **Kaggle微调**：使用 `kaggle_notebook_template.ipynb`
3. **导出GGUF**：转换为Ollama可用格式
4. **本地部署**：使用Ollama运行

### 关键技术

- **基础模型**：Qwen2.5-1.5B-Instruct
- **微调方法**：QLoRA 4-bit量化
- **优化技术**：DPO（直接偏好优化）强化学习
- **模型大小**：0.92GB（Q4_K_M量化）
- **推理速度**：10-20 tokens/秒（CPU）

详见 [TRAINING_GUIDE.md](TRAINING_GUIDE.md)

---

## 🧠 记忆系统

### 三层记忆架构

| 层级 | 存储 | 内容 | 持久化 |
|------|------|------|--------|
| 短期记忆 | 内存 | 最近5轮对话 | ❌ |
| 中期记忆 | JSON | 本次会话摘要 | ✅ |
| 长期记忆 | Markdown | 跨会话档案 | ✅ |

### 记忆示例

```json
{
  "player_input": "你喝醉了吗？",
  "npc_response": "哈哈，酒中仙岂会醉？来，干一杯！",
  "emotion": "happy",
  "location": "长安城-醉仙楼",
  "timestamp": "2026-03-09T10:30:00"
}
```

---

## 🎬 导演系统

### 核心功能

- **剧本管理**：维护主线/支线剧本库
- **剧本截面**：根据游戏状态动态生成system prompt
- **角色调度**：管理多个NPC的状态和行为
- **输出审核**：确保NPC回复符合人设

### 角色配置示例

```json
{
  "name": "李白",
  "title": "青莲居士",
  "personality": ["狂放不羁", "嗜酒如命", "诗意盎然"],
  "speech_patterns": ["说话豪爽直接", "喜欢用诗句表达情感"],
  "background": "唐代著名诗人，被后人誉为'诗仙'...",
  "knowledge": ["精通诗词歌赋", "擅长剑术", "熟悉长安城"]
}
```

---

## ⚡ 端云协同

### 智能路由策略

| 场景 | 选择模型 | 延迟 |
|------|---------|------|
| 日常对话 | 本地Ollama | <3s |
| 复杂推理 | Gemini/GLM | 1-2s |
| 网络离线 | 强制本地 | <3s |
| 云端超时 | 降级本地 | <3s |

### 复杂度评估

系统自动评估输入复杂度（0-1），决定使用哪个模型：

```python
# 复杂度因素
- 输入长度
- 复杂关键词（为什么/分析/推理等）
- 多句/多问题
```

---

## 🛠️ 高级功能

### 可用命令（Demo中）

| 命令 | 说明 |
|------|------|
| `/help` | 显示帮助信息 |
| `/memory` | 查看当前记忆 |
| `/clear` | 清空记忆 |
| `/cloud` | 强制使用云模型 |
| `/local` | 强制使用本地模型 |
| `/exit` | 退出Demo |

### 添加新角色

1. 在 `characters/` 目录创建JSON文件
2. 修改 `config.yaml` 中的 `default_character`
3. 重新运行Demo

---

## 📊 性能指标

| 指标 | 数值 |
|------|------|
| 模型大小 | 0.92GB（量化后） |
| 内存占用 | 2.0-2.8GB |
| 推理速度 | 10-20 tokens/秒（CPU） |
| 响应延迟 | <3秒（本地） |
| API成本节省 | 80%（vs 纯云端） |

---

## 📝 技术栈

- **模型训练**：PyTorch, Unsloth, PEFT, DPO
- **本地部署**：Ollama, GGUF
- **云端API**：Gemini API, GLM API
- **后端**：Python, asyncio
- **数据格式**：JSON, YAML, Markdown

---

## 🤝 贡献

欢迎提交Issue和PR！

---

## 📄 许可证

MIT License

---

## 🙏 致谢

- [Ollama](https://ollama.ai/) - 本地模型部署
- [Unsloth](https://github.com/unslothai/unsloth) - 高效微调框架
- [Qwen](https://github.com/QwenLM/Qwen) - 基础模型
