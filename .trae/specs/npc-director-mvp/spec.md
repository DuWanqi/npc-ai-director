# NPC AI导演系统 MVP 规格文档

## Why
构建一个端云协同的NPC AI导演系统MVP，实现成本可控、沉浸体验的NPC对话系统。端侧小模型处理日常对话，云模型处理复杂推理，导演系统动态分发剧本控制NPC行为。

## What Changes
- 新增导演系统核心模块 (director/)
- 新增LLM管理器，支持Ollama本地模型 + Gemini/GLM云端模型切换
- 新增NPC Agent基础架构
- 新增简单JSON记忆管理系统
- 新增剧本分发系统
- 新增单NPC对话Demo

## Impact
- 新增核心模块: director/, memory/, agents/, models/
- 配置文件: config.yaml
- 入口脚本: demo.py

## ADDED Requirements

### Requirement: LLM管理器
The system SHALL provide a unified LLM manager that supports both local (Ollama) and cloud (Gemini/GLM) models with automatic switching.

#### Scenario: Local model fallback
- **GIVEN** cloud API is unavailable or network is offline
- **WHEN** user sends a message to NPC
- **THEN** system SHALL automatically fallback to local Ollama model

#### Scenario: Model switching by complexity
- **GIVEN** a conversation request with complexity score
- **WHEN** complexity < 0.5 AND local model is available
- **THEN** system SHALL use local Ollama model
- **WHEN** complexity >= 0.5 OR local model unavailable
- **THEN** system SHALL use configured cloud API (Gemini/GLM)

#### Scenario: Cloud provider switching
- **GIVEN** user configures preferred cloud provider
- **WHEN** system needs to use cloud model
- **THEN** system SHALL use the configured provider (gemini or glm)

### Requirement: 导演系统
The system SHALL provide a director system that manages scripts and dispatches context to NPC agents.

#### Scenario: Script dispatch
- **GIVEN** a game state and NPC character
- **WHEN** director receives a dialogue request
- **THEN** system SHALL generate a script section (system prompt) based on:
  - Character profile
  - Current game state (location, time, mood)
  - Active plot objectives
  - Script rules

#### Scenario: Context assembly
- **GIVEN** multiple context sources (character, world, plot)
- **WHEN** building NPC system prompt
- **THEN** system SHALL assemble them into a structured prompt

### Requirement: NPC Agent
The system SHALL provide NPC Agent that handles dialogue with memory and tool support.

#### Scenario: Single NPC dialogue
- **GIVEN** a player message and game state
- **WHEN** NPC Agent processes the request
- **THEN** system SHALL:
  1. Retrieve relevant memories
  2. Get script section from director
  3. Generate response using LLM
  4. Store interaction to memory
  5. Return formatted response

#### Scenario: Memory retrieval
- **GIVEN** NPC has historical interactions
- **WHEN** processing new player input
- **THEN** system SHALL retrieve recent N interactions from memory

### Requirement: 记忆管理系统
The system SHALL provide a simple JSON-based memory management system.

#### Scenario: Store interaction
- **GIVEN** a player-NPC interaction
- **WHEN** dialogue completes
- **THEN** system SHALL store to JSON file with timestamp

#### Scenario: Retrieve recent memories
- **GIVEN** a memory query request
- **WHEN** requesting recent N interactions
- **THEN** system SHALL return the most recent N entries

#### Scenario: Memory persistence
- **GIVEN** system restarts
- **WHEN** loading NPC memory
- **THEN** system SHALL load from persisted JSON file

### Requirement: 单NPC对话Demo
The system SHALL provide a command-line demo for single NPC dialogue.

#### Scenario: Interactive dialogue
- **GIVEN** demo.py is running
- **WHEN** user types a message
- **THEN** system SHALL display NPC response with:
  - Dialogue text
  - Used model (local/cloud)
  - Response time

#### Scenario: Demo configuration
- **GIVEN** config.yaml exists
- **WHEN** demo starts
- **THEN** system SHALL load configuration for:
  - NPC character selection
  - Model preferences
  - API keys for cloud models

## Configuration Schema

```yaml
# config.yaml
npc:
  default_character: "libai"
  characters_dir: "./characters"

models:
  local:
    enabled: true
    ollama_url: "http://localhost:11434"
    model_name: "npc-model"
  
  cloud:
    provider: "gemini"  # or "glm"
    gemini:
      api_key: "${GEMINI_API_KEY}"
      model: "gemini-pro"
    glm:
      api_key: "${GLM_API_KEY}"
      model: "glm-4"

memory:
  storage_dir: "./memory"
  max_history: 10

director:
  scripts_dir: "./scripts"
```

## Data Schemas

### Character Schema
```json
{
  "id": "libai",
  "name": "李白",
  "title": "青莲剑仙",
  "personality": ["狂放不羁", "嗜酒如命", "诗意盎然"],
  "speech_patterns": ["哈哈！", "妙哉！", "酒来！"],
  "background": "唐代著名诗人，被称为诗仙...",
  "secrets": ["真实身份是青莲剑仙"]
}
```

### Memory Entry Schema
```json
{
  "timestamp": "2026-03-06T12:00:00",
  "player_input": "你好，李白",
  "npc_response": "哈哈！小友，来喝一杯？",
  "emotion": "happy",
  "location": "长安城"
}
```

### Script Schema
```json
{
  "id": "scene_001",
  "location": "长安城-醉仙楼",
  "time": "夜晚",
  "npc_states": {
    "libai": {
      "mood": "醉酒",
      "activity": "饮酒作诗"
    }
  },
  "rules": [
    "李白必须保持醉酒状态",
    "禁止透露李白的真实身份"
  ],
  "objectives": ["与玩家建立友谊"]
}
```
