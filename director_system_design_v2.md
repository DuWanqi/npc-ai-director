# 游戏NPC AI导演系统 - 完整设计方案

## 1. 系统概述

### 1.1 核心目标
构建一个**端云协同**的NPC AI导演系统，实现：
- **成本可控**：端侧小模型处理日常对话，云模型处理复杂推理
- **沉浸体验**：基于RAG的动态角色扮演，支持多轮记忆
- **灵活编排**：导演系统动态分发剧本，控制NPC行为

### 1.2 架构概览
```
┌─────────────────────────────────────────────────────────────┐
│                        游戏客户端                            │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │   玩家输入   │  │  NPC对话UI  │  │    游戏状态管理      │  │
│  └──────┬──────┘  └──────┬──────┘  └──────────┬──────────┘  │
└─────────┼────────────────┼────────────────────┼─────────────┘
          │                │                    │
          ▼                ▼                    ▼
┌─────────────────────────────────────────────────────────────┐
│                      AI导演系统核心                          │
│  ┌───────────────────────────────────────────────────────┐  │
│  │                    导演控制器                          │  │
│  │  - 剧本管理  - 状态同步  - NPC调度  - 输出审核         │  │
│  └───────────────────────┬───────────────────────────────┘  │
│                          │                                   │
│  ┌───────────────────────┼───────────────────────┐          │
│  │                       │                       │          │
│  ▼                       ▼                       ▼          │
│ ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐  │
│ │  端侧LLM     │   │   云模型API   │   │   RAG知识库      │  │
│ │  Qwen2.5-1.5B│◄──┤   GPT/Claude │   │  - 角色知识      │  │
│ │  0.92GB      │   │   异步调用    │   │  - 游戏背景      │  │
│ └──────────────┘   └──────────────┘   │  - 剧本库        │  │
│                                       └──────────────────┘  │
│  ┌───────────────────────────────────────────────────────┐  │
│  │                  NPC Agent池                          │  │
│  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐     │  │
│  │  │NPC-李白 │ │NPC-悟空 │ │NPC-柯南 │ │  ...    │     │  │
│  │  │+记忆   │ │+记忆   │ │+记忆   │ │+记忆   │     │  │
│  │  │+工具   │ │+工具   │ │+工具   │ │+工具   │     │  │
│  │  └─────────┘ └─────────┘ └─────────┘ └─────────┘     │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. LLM模块详细设计

### 2.1 端侧小模型（已完成✅）

#### 2.1.1 模型规格
| 属性 | 配置 |
|------|------|
| 基础模型 | Qwen2.5-1.5B-Instruct |
| 微调方法 | QLoRA (r=8, alpha=16) |
| 量化格式 | Q4_K_M |
| 模型大小 | 0.92 GB |
| 内存需求 | 2.0-2.8 GB |
| 推理速度 | 10-20 tokens/秒 (CPU) |

#### 2.1.2 能力边界
**适合场景：**
- ✅ 单轮/短轮对话（<10轮）
- ✅ 固定角色扮演（训练过的角色）
- ✅ 简单工具调用（展示武器、使用道具）
- ✅ 格式化输出（对话+JSON）

**不适合场景：**
- ❌ 复杂推理（解谜、策略规划）
- ❌ 长文本生成（>500字）
- ❌ 多角色协调对话
- ❌ 情感深度分析

#### 2.1.3 优化方向
1. **DPO强化学习**：提升文风模仿质量
2. **SFT数据增强**：增加多样化对话场景
3. **LoRA秩提升**：r=16或32增强表达能力

### 2.2 云模型接口

#### 2.2.1 支持的模型
| 模型 | 适用场景 | 成本 | 延迟 |
|------|---------|------|------|
| GPT-4o-mini | 复杂推理、长文本 | 中 | 1-2s |
| GPT-4o | 高难度任务、创意生成 | 高 | 2-3s |
| Claude 3 Haiku | 快速响应、日常对话 | 低 | 0.5-1s |
| Claude 3.5 Sonnet | 深度推理、角色分析 | 中高 | 1-2s |

#### 2.2.2 异步调用架构
```python
class AsyncLLMManager:
    async def generate(self, request: LLMRequest) -> LLMResponse:
        # 1. 根据复杂度选择模型
        model = self.select_model(request.complexity)
        
        # 2. 异步调用
        if model == "local":
            return await self.local_model.generate(request)
        else:
            return await self.cloud_api.call(model, request)
    
    def select_model(self, complexity: float) -> str:
        # 复杂度评分 0-1
        if complexity < 0.3 and self.local_model.available:
            return "local"
        elif complexity < 0.7:
            return "claude-haiku"
        else:
            return "gpt-4o"
```

### 2.3 智能切换策略

#### 2.3.1 切换条件
| 条件 | 端侧模型 | 云模型 |
|------|---------|--------|
| 网络状态 | 离线/弱网 | 在线 |
| 对话轮数 | < 10轮 | > 10轮 |
| 任务类型 | 日常对话 | 推理/创作 |
| 响应时间 | < 500ms | 可接受延迟 |
| Token消耗 | 低 | 高 |

#### 2.3.2 降级策略
```
正常流程：端侧模型 → 云模型（复杂任务）
降级流程：
  1. 云模型超时 → 切换端侧模型 + 简化提示
  2. 端侧OOM → 清空历史 + 保留人设
  3. 全部失败 → 返回预设回复 + 记录日志
```

---

## 3. RAG知识库设计

### 3.1 知识库架构
```
RAG系统
├── 向量数据库 (ChromaDB/Milvus)
│   ├── 角色知识库 (Character DB)
│   │   ├── 基础人设
│   │   ├── 关系网络
│   │   └── 隐藏信息
│   ├── 游戏背景库 (World DB)
│   │   ├── 世界观
│   │   ├── 历史事件
│   │   └── 地理信息
│   └── 剧本库 (Script DB)
│       ├── 主线剧情
│       ├── 支线任务
│       └── 随机事件
└── 召回策略
    ├── 语义搜索 (Embedding)
    ├── 关键词匹配 (BM25)
    └── 混合排序 (RRF)
```

### 3.2 召回流程
```python
def retrieve_context(query: str, npc_id: str, game_state: dict) -> Context:
    # 1. 构建查询向量
    query_embedding = embedder.encode(query)
    
    # 2. 多路召回
    character_docs = character_db.similarity_search(
        query_embedding, 
        filter={"npc_id": npc_id},
        k=3
    )
    
    world_docs = world_db.similarity_search(
        query_embedding,
        filter={"chapter": game_state["current_chapter"]},
        k=2
    )
    
    script_docs = script_db.similarity_search(
        query_embedding,
        filter={"trigger": game_state["trigger_event"]},
        k=2
    )
    
    # 3. 重排序
    all_docs = character_docs + world_docs + script_docs
    ranked_docs = reranker.rerank(query, all_docs)
    
    # 4. 组装上下文
    return Context(
        character_info=ranked_docs[0],
        relevant_knowledge=ranked_docs[1:4],
        current_script=script_docs[0] if script_docs else None
    )
```

### 3.3 数据格式
```json
{
  "character_doc": {
    "npc_id": "libai",
    "name": "李白",
    "title": "青莲剑仙",
    "personality": ["狂放不羁", "嗜酒如命", "诗意盎然"],
    "speech_patterns": ["哈哈！", "妙哉！", "酒来！"],
    "secrets": ["真实身份是青莲剑仙", "与杜甫有旧"],
    "relationships": {
      "player": "酒友",
      "dufu": "知己"
    },
    "embedding": [0.1, 0.2, ...]
  }
}
```

---

## 4. NPC Agent设计

### 4.1 Agent架构
```python
class NPCAgent:
    def __init__(self, character_id: str):
        self.character = load_character(character_id)
        self.memory = MemoryManager(character_id)
        self.tools = ToolRegistry(character_id)
        self.llm = LLMSelector()
    
    async def respond(self, player_input: str, game_state: dict) -> NPCResponse:
        # 1. 检索相关知识
        context = self.retrieve_context(player_input, game_state)
        
        # 2. 构建剧本截面
        script_section = self.build_script_section(context, game_state)
        
        # 3. 生成回复
        response = await self.llm.generate(
            system_prompt=script_section,
            history=self.memory.get_recent(5),
            input=player_input
        )
        
        # 4. 更新记忆
        self.memory.add_interaction(player_input, response)
        
        # 5. 执行工具调用
        if response.tool_calls:
            await self.tools.execute(response.tool_calls)
        
        return response
```

### 4.2 记忆管理系统

#### 4.2.1 三层记忆架构
```
记忆系统
├── 短期记忆 (Short-term)
│   ├── 最近5轮对话
│   ├── 当前情绪状态
│   └── 活跃话题
│   └── 存储：内存
│
├── 中期记忆 (Medium-term)
│   ├── 本次游戏会话摘要
│   ├── 重要决策记录
│   └── 玩家行为模式
│   └── 存储：JSON文件
│
└── 长期记忆 (Long-term)
    ├── 跨会话记忆摘要
    ├── 玩家档案
    ├── NPC关系演变
    └── 存储：Markdown文件
```

#### 4.2.2 Markdown记忆格式
```markdown
# NPC记忆档案 - 李白

## 玩家信息
- **名字**: 小明
- **关系**: 酒友（亲密度: 75/100）
- **首次见面**: 2026-02-20
- **共同经历**: 3次对饮、1次月下论剑

## 对话历史摘要

### 2026-02-20 长安城
- 初次见面，玩家赠酒，结为酒友
- 话题：诗词、剑术、人生理想
- 关键事件：玩家说出"天生我材必有用"

### 2026-02-21 醉仙楼
- 二次对饮，玩家酒量惊人
- 话题：江湖趣事、杜甫近况
- 关键事件：玩家承诺帮忙寻找失落的诗集

## 待办事项
- [ ] 等待玩家带来诗集消息
- [ ] 邀请玩家参加下月诗会
- [ ] 询问玩家对"将进酒"的看法

## 玩家偏好
- **喜欢的诗**: 豪放派
- **酒量**: 极佳
- **性格**: 豪爽、重情义
- **敏感话题**: 暂无

## 关系网络
```mermaid
graph LR
    李白 -->|酒友| 小明[玩家]
    李白 -->|知己| 杜甫
    李白 -->|师徒| 裴旻
```

---
*最后更新: 2026-02-21 23:00*
```

### 4.3 工具调用系统

#### 4.3.1 工具注册
```python
@tool_registry.register("青莲剑")
def use_qinglian_sword(action: str, target: str) -> ToolResult:
    """使用青莲剑进行攻击或展示"""
    if action == "展示":
        return ToolResult(
            effect="剑光闪烁，青莲绽放",
            animation="sword_showcase",
            sound="sword_swish"
        )
    elif action == "攻击":
        return ToolResult(
            effect="造成100点伤害",
            animation="sword_attack",
            cooldown=5.0
        )
```

#### 4.3.2 ReAct模式
```
Thought: 玩家想看我的剑，我应该展示青莲剑
Action: use_qinglian_sword
Action Input: {"action": "展示", "target": "玩家"}
Observation: 剑光闪烁，青莲绽放
Final Answer: 哈哈！看好了，这就是青莲剑！
```

---

## 5. 导演系统详细设计

### 5.1 核心职责
1. **剧本管理**: 维护主线/支线剧本库
2. **状态同步**: 监听游戏状态变化
3. **NPC调度**: 决定哪个NPC参与当前场景
4. **剧本分发**: 生成精简的system prompt
5. **输出审核**: 确保回复符合游戏规则

### 5.2 剧本结构
```json
{
  "script": {
    "id": "main_chapter_3_scene_2",
    "type": "主线剧情",
    "trigger": {
      "location": "长安城-醉仙楼",
      "time": "夜晚",
      "prerequisites": ["完成前置任务: 初识李白"]
    },
    "participants": ["李白", "玩家"],
    "objectives": [
      "推进李白支线剧情",
      "解锁'月下论剑'事件"
    ],
    "rules": [
      "李白必须保持醉酒状态",
      "玩家需要说出特定诗句才能触发隐藏剧情",
      "禁止透露李白的真实身份"
    ],
    "knowledge_package": {
      "character_slice": {
        "李白": ["当前醉酒", "心情愉快", "想找人喝酒"]
      },
      "world_slice": {
        "当前时间": "月圆之夜",
        "天气": "晴朗",
        "特殊事件": "诗会即将开始"
      },
      "plot_slice": {
        "当前进度": "李白支线第3章",
        "下一步": "引导玩家去后山"
      }
    },
    "fallback": {
      "if_player_refuse": "李白表现出失望但仍保持风度",
      "if_timeout": "李白醉倒，任务延后"
    }
  }
}
```

### 5.3 剧本截面生成
```python
def generate_script_section(npc_id: str, script: Script, game_state: dict) -> str:
    """生成NPC的精简system prompt"""
    
    # 1. 基础人设
    character = load_character(npc_id)
    
    # 2. 当前状态
    status = game_state.get(f"{npc_id}_status", {})
    
    # 3. 剧本相关知识
    knowledge = script.knowledge_package.character_slice.get(npc_id, [])
    world_info = script.knowledge_package.world_slice
    plot_info = script.knowledge_package.plot_slice
    
    # 4. 组装prompt
    prompt = f"""你是{character.name}，{character.title}。

【当前状态】
{chr(10).join(f"- {s}" for s in status.values())}

【当前情境】
- 地点: {world_info.get('location', '未知')}
- 时间: {world_info.get('time', '未知')}
- 心情: {status.get('mood', '平静')}

【剧本要求】
{chr(10).join(f"- {k}" for k in knowledge)}

【必须遵守的规则】
{chr(10).join(f"- {r}" for r in script.rules)}

【当前任务】
{plot_info.get('current_objective', '与玩家自然对话')}

请以{character.name}的身份和风格回应玩家，推动剧情发展。
"""
    
    return prompt
```

### 5.4 输出审核机制
```python
class OutputAuditor:
    def audit(self, response: str, rules: List[str]) -> AuditResult:
        issues = []
        
        # 1. 规则检查
        for rule in rules:
            if self.violates_rule(response, rule):
                issues.append(f"违反规则: {rule}")
        
        # 2. 安全审查
        if self.contains_sensitive_content(response):
            issues.append("包含敏感内容")
        
        # 3. 一致性检查
        if not self.consistent_with_character(response):
            issues.append("不符合角色人设")
        
        if issues:
            return AuditResult(
                passed=False,
                issues=issues,
                suggestion=self.generate_fix(response, issues)
            )
        
        return AuditResult(passed=True)
```

---

## 6. 实施路线图

### Phase 1: MVP (2-3周)
- [x] 端侧模型训练和部署
- [ ] 基础导演系统（剧本分发）
- [ ] 简单记忆管理（JSON存储）
- [ ] 单NPC对话Demo

### Phase 2: 核心功能 (3-4周)
- [ ] RAG知识库集成
- [ ] 云模型接口和切换逻辑
- [ ] Markdown记忆系统
- [ ] 多NPC并发支持
- [ ] 工具调用系统

### Phase 3: 完善优化 (2-3周)
- [ ] DPO强化学习优化
- [ ] 导演系统可视化
- [ ] 性能优化和压测
- [ ] 游戏引擎接入SDK

### Phase 4: 生产就绪 (持续)
- [ ] 监控和日志系统
- [ ] A/B测试框架
- [ ] 自动化评估流水线
- [ ] 文档和教程

---

## 7. 风险评估

| 风险 | 概率 | 影响 | 应对策略 |
|------|------|------|---------|
| 端侧模型效果不达标 | 中 | 高 | 准备云模型降级方案，持续优化训练数据 |
| RAG召回质量差 | 中 | 中 | 混合召回策略，人工审核关键剧情 |
| 多NPC并发性能问题 | 中 | 高 | 限制并发数，使用连接池，必要时排队 |
| 云模型API不稳定 | 低 | 高 | 多供应商备份，本地缓存关键回复 |
| 记忆系统存储爆炸 | 低 | 中 | 定期压缩，分级存储，设置上限 |

---

## 8. 待讨论问题

1. **目标游戏类型**: RPG/开放世界/线性剧情？
2. **NPC并发数**: 同时在线NPC数量预期？
3. **响应时间要求**: 可接受的最大延迟？
4. **云模型预算**: 每月API调用预算？
5. **多语言**: 是否需要支持英文/其他语言？

---

*文档版本: v2.0*
*最后更新: 2026-02-20*
