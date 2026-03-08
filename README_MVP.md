# NPC AI导演系统 - MVP版本

基于端云协同的NPC AI导演系统最小可行产品(MVP)。

## 功能特性

- **端云协同**: 本地Ollama模型 + 云端Gemini/GLM API智能切换
- **导演系统**: 剧本管理和NPC调度，动态生成系统提示
- **记忆管理**: JSON-based记忆存储，支持多轮对话
- **角色扮演**: 基于配置的角色人设和语言风格
- **交互Demo**: 命令行交互式对话演示

## 项目结构

```
.
├── agents/              # NPC Agent模块
│   ├── __init__.py
│   └── npc_agent.py     # NPC Agent核心实现
├── director/            # 导演系统模块
│   ├── __init__.py
│   └── director.py      # 剧本管理和角色加载
├── memory/              # 记忆管理模块
│   ├── __init__.py
│   └── memory_manager.py # JSON记忆存储
├── models/              # LLM模型管理
│   ├── __init__.py
│   └── llm_manager.py   # Ollama/Gemini/GLM客户端
├── characters/          # 角色配置目录
│   └── libai.json       # 示例角色：李白
├── scripts/             # 剧本目录
│   └── default_scene.json # 默认剧本
├── memory_storage/      # 记忆存储目录
├── config.yaml          # 主配置文件
├── config.py            # 配置管理模块
├── demo.py              # 交互式演示入口
├── requirements.txt     # Python依赖
└── .env.example         # 环境变量模板
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，并填写API密钥：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```env
# Gemini API (推荐，免费额度较高)
GEMINI_API_KEY=your_gemini_api_key

# 或 GLM API (智谱AI)
GLM_API_KEY=your_glm_api_key
```

### 3. 配置Ollama本地模型（可选）

如果使用本地模型，确保Ollama已安装并运行：

```bash
# 检查Ollama状态
ollama list

# 如果没有npc-model，创建它
ollama create npc-model -f ./ollama/Modelfile
```

### 4. 运行演示

```bash
python demo.py
```

## 使用说明

### Demo命令

在交互式对话中，可以使用以下命令：

- `/help` - 显示帮助信息
- `/exit` 或 `/quit` - 退出程序
- `/reset` - 清空当前记忆
- `/model` - 切换强制云模型模式
- `/status` - 显示当前状态
- `/info` - 显示角色信息
- `/memory` - 显示记忆摘要
- `/location <地点>` - 设置当前地点
- `/time <时间>` - 设置当前时间

### 配置说明

编辑 `config.yaml` 修改配置：

```yaml
npc:
  default_character: "libai"  # 默认角色ID
  characters_dir: "./characters"

models:
  local:
    enabled: true
    ollama_url: "http://localhost:11434"
    model_name: "npc-model"
  
  cloud:
    provider: "gemini"  # gemini 或 glm
    gemini:
      api_key: "${GEMINI_API_KEY}"
      model: "gemini-2.0-flash"
    glm:
      api_key: "${GLM_API_KEY}"
      model: "glm-4"

memory:
  storage_dir: "./memory_storage"
  max_history: 10  # 最大历史记录数
```

### 创建新角色

在 `characters/` 目录下创建新的JSON文件：

```json
{
  "name": "角色名称",
  "title": "角色称号",
  "personality": ["性格特点1", "性格特点2"],
  "speech_patterns": ["口头禅1", "口头禅2"],
  "background": "角色背景故事",
  "secrets": ["秘密1", "秘密2"],
  "knowledge": ["知识1", "知识2"]
}
```

### 创建新剧本

在 `scripts/` 目录下创建新的JSON文件：

```json
{
  "type": "场景类型",
  "location": "地点",
  "time": "时间",
  "npc_states": {
    "角色ID": {
      "mood": "情绪",
      "activity": "活动"
    }
  },
  "rules": ["规则1", "规则2"],
  "objectives": ["目标1", "目标2"]
}
```

## 模型切换策略

系统根据以下策略自动选择模型：

1. **复杂度评估**: 根据输入长度、关键词、句子数评估复杂度(0-1)
2. **阈值判断**: 复杂度 < 0.5 使用本地模型，否则使用云模型
3. **Fallback机制**: 云模型失败时自动回退到本地模型
4. **强制模式**: 使用 `/model` 命令可强制使用云模型

## API密钥获取

### Gemini API

1. 访问 https://makersuite.google.com/app/apikey
2. 登录Google账号
3. 创建API密钥

### GLM API (智谱AI)

1. 访问 https://open.bigmodel.cn/
2. 注册/登录账号
3. 在控制台创建API密钥

## 注意事项

1. **API密钥安全**: 不要将 `.env` 文件提交到版本控制
2. **记忆存储**: 记忆文件存储在 `memory_storage/` 目录，可定期备份
3. **模型选择**: 本地模型适合简单对话，复杂推理建议使用云模型
4. **网络要求**: 使用云模型需要网络连接

## 扩展开发

### 添加新的LLM提供商

在 `models/llm_manager.py` 中：

1. 创建新的Client类继承 `BaseLLMClient`
2. 实现 `generate()` 和 `health_check()` 方法
3. 在 `LLMManager._init_clients()` 中添加初始化逻辑

### 自定义复杂度评估

修改 `BaseLLMClient._estimate_complexity()` 方法

## 许可证

MIT License
