# NPC AI导演系统 MVP 检查清单

## 代码实现检查

- [x] 项目结构完整
  - [x] director/ 目录存在且包含 __init__.py
  - [x] models/ 目录存在且包含 __init__.py
  - [x] memory/ 目录存在且包含 __init__.py
  - [x] agents/ 目录存在且包含 __init__.py
  - [x] characters/ 目录存在
  - [x] scripts/ 目录存在
  - [x] memory_storage/ 目录存在

- [x] 配置管理系统
  - [x] config.yaml 模板可正常加载
  - [x] 支持环境变量 ${VAR} 替换
  - [x] 配置验证逻辑正常工作
  - [x] 缺失配置时给出清晰错误提示

- [x] LLM管理器
  - [x] OllamaClient 可连接本地服务
  - [x] OllamaClient generate() 返回正确格式
  - [x] GeminiClient 可调用API
  - [x] GLMClient 可调用API
  - [x] 模型切换逻辑正常工作
  - [x] Fallback机制在云端失败时生效

- [x] 记忆管理系统
  - [x] 可加载历史记忆文件
  - [x] 可保存新的对话记录
  - [x] get_recent(n) 返回正确数量的记录
  - [x] JSON文件持久化正常

- [x] 导演系统
  - [x] 可加载角色配置
  - [x] 可加载剧本配置
  - [x] generate_script_section() 生成有效prompt
  - [x] 上下文组装逻辑正确

- [x] NPC Agent
  - [x] respond() 方法完整执行流程
  - [x] 正确检索记忆
  - [x] 正确调用导演系统
  - [x] 正确调用LLM生成
  - [x] 正确存储新记忆
  - [x] 返回格式包含文本和元数据

- [x] Demo脚本
  - [x] 可正常启动
  - [x] 交互式输入工作正常
  - [x] 显示模型来源和响应时间
  - [x] /reset 命令可清空记忆
  - [x] /exit 命令可正常退出
  - [x] /model 命令可切换模型

## 示例数据检查

- [x] characters/libai.json 存在且格式正确
- [x] scripts/default_scene.json 存在且格式正确
- [x] config.yaml 包含所有必要配置项
- [x] .env.example 包含所有环境变量

## 依赖检查

- [x] requirements.txt 包含所有依赖
  - [x] requests (API调用)
  - [x] pyyaml (配置解析)
  - [x] 其他必要依赖

## 文档检查

- [x] README_MVP.md 包含：
  - [x] 项目简介
  - [x] 安装步骤
  - [x] 配置说明
  - [x] 使用方法
  - [x] 目录结构说明
