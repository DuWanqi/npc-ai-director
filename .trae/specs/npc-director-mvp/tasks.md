# NPC AI导演系统 MVP 任务列表

## 任务依赖关系
```
Task 1 (项目结构) 
  ├── Task 2 (配置管理)
  ├── Task 3 (LLM管理器)
  ├── Task 4 (记忆系统)
  ├── Task 5 (导演系统)
  ├── Task 6 (NPC Agent)
  └── Task 7 (Demo)
```

## 任务详情

- [x] Task 1: 创建项目基础结构和目录
  - [x] 1.1 创建 director/ 目录和 __init__.py
  - [x] 1.2 创建 models/ 目录和 __init__.py
  - [x] 1.3 创建 memory/ 目录和 __init__.py
  - [x] 1.4 创建 agents/ 目录和 __init__.py
  - [x] 1.5 创建 characters/ 目录
  - [x] 1.6 创建 scripts/ 目录
  - [x] 1.7 创建 memory/ 存储目录

- [x] Task 2: 实现配置管理系统
  - [x] 2.1 创建 config.yaml 模板
  - [x] 2.2 实现 config.py 配置加载器
  - [x] 2.3 支持环境变量替换 (${VAR})
  - [x] 2.4 添加配置验证逻辑

- [x] Task 3: 实现LLM管理器 (核心)
  - [x] 3.1 创建 llm_manager.py 基类
  - [x] 3.2 实现 OllamaClient (本地模型)
    - [x] 3.2.1 实现 generate() 方法
    - [x] 3.2.2 实现 health_check() 方法
  - [x] 3.3 实现 GeminiClient (云端模型)
    - [x] 3.3.1 实现 generate() 方法
    - [x] 3.3.2 实现 API 错误处理
  - [x] 3.4 实现 GLMClient (云端模型)
    - [x] 3.4.1 实现 generate() 方法
    - [x] 3.4.2 实现 API 错误处理
  - [x] 3.5 实现模型切换逻辑
    - [x] 3.5.1 实现复杂度评估 (简单/复杂)
    - [x] 3.5.2 实现 fallback 机制
    - [x] 3.5.3 实现云模型选择 (Gemini/GLM)

- [x] Task 4: 实现记忆管理系统
  - [x] 4.1 创建 memory_manager.py
  - [x] 4.2 实现 load_memory() 加载历史
  - [x] 4.3 实现 save_interaction() 存储对话
  - [x] 4.4 实现 get_recent() 获取最近N条
  - [x] 4.5 实现 JSON 文件持久化
  - [x] 4.6 添加记忆摘要功能 (可选)

- [x] Task 5: 实现导演系统
  - [x] 5.1 创建 director.py 核心类
  - [x] 5.2 实现 load_character() 加载角色
  - [x] 5.3 实现 load_script() 加载剧本
  - [x] 5.4 实现 generate_script_section() 生成系统提示
  - [x] 5.5 实现 build_context() 组装上下文
  - [x] 5.6 创建示例角色 (李白)
  - [x] 5.7 创建示例剧本

- [x] Task 6: 实现NPC Agent
  - [x] 6.1 创建 npc_agent.py 核心类
  - [x] 6.2 实现 respond() 对话方法
  - [x] 6.3 集成记忆检索逻辑
  - [x] 6.4 集成导演系统调用
  - [x] 6.5 集成LLM生成
  - [x] 6.6 实现记忆存储
  - [x] 6.7 返回格式化响应

- [x] Task 7: 实现单NPC对话Demo
  - [x] 7.1 创建 demo.py 入口脚本
  - [x] 7.2 实现交互式命令行界面
  - [x] 7.3 显示模型使用信息和响应时间
  - [x] 7.4 支持特殊命令 (/reset, /exit, /model)
  - [x] 7.5 添加错误处理和用户提示

- [x] Task 8: 创建示例数据
  - [x] 8.1 创建 characters/libai.json 角色配置
  - [x] 8.2 创建 scripts/default_scene.json 默认剧本
  - [x] 8.3 创建 config.yaml 示例配置

- [x] Task 9: 添加依赖和文档
  - [x] 9.1 更新 requirements.txt
  - [x] 9.2 创建 README_MVP.md 使用说明
  - [x] 9.3 添加 .env.example 环境变量模板
