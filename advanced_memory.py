"""
高级记忆管理系统
- 短期记忆：最近几轮对话
- 长期记忆：关键信息摘要
- 实体记忆：角色关系、重要事件
"""
import requests
import json
from typing import List, Dict

class AdvancedNPCMemory:
    def __init__(self, model="npc-ai"):
        self.model = model
        
        # 三层记忆
        self.short_term = []      # 短期：最近对话（4-6轮）
        self.long_term = []       # 长期：对话摘要
        self.entity_memory = {    # 实体：关键信息
            "玩家名字": None,
            "讨论过的话题": [],
            "重要事件": [],
            "玩家偏好": {}
        }
        
        self.character = "李白"
        self.turn_count = 0
    
    def chat(self, user_input: str) -> str:
        self.turn_count += 1
        
        # 构建上下文
        context = self._build_context()
        
        messages = [
            {"role": "system", "content": context},
            *self.short_term,
            {"role": "user", "content": user_input}
        ]
        
        # 调用模型
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False
            }
        )
        
        reply = response.json()["message"]["content"]
        
        # 更新记忆
        self._update_memory(user_input, reply)
        
        # 定期压缩
        if self.turn_count % 5 == 0:
            self._compress_memory()
        
        return reply
    
    def _build_context(self) -> str:
        """构建系统提示词"""
        context = f"""你是《王者荣耀》中的{self.character}。
人设：青莲剑仙，狂放不羁，喜欢喝酒作诗。

【长期记忆】
{chr(10).join(self.long_term[-3:]) if self.long_term else "暂无"}

【重要信息】
- 玩家名字：{self.entity_memory['玩家名字'] or '未知'}
- 讨论过的话题：{', '.join(self.entity_memory['讨论过的话题'][-5:])}
- 重要事件：{', '.join(self.entity_memory['重要事件'][-3:])}

请根据以上记忆进行对话，保持角色一致性。"""
        
        return context
    
    def _update_memory(self, user_input: str, reply: str):
        """更新短期记忆"""
        self.short_term.append({"role": "user", "content": user_input})
        self.short_term.append({"role": "assistant", "content": reply})
        
        # 只保留最近6轮（12条消息）
        if len(self.short_term) > 12:
            self.short_term = self.short_term[-12:]
        
        # 提取关键信息（简单规则）
        if "我叫" in user_input or "我是" in user_input:
            # 提取名字
            import re
            match = re.search(r'[我叫是](\w+)', user_input)
            if match:
                self.entity_memory["玩家名字"] = match.group(1)
        
        # 记录话题
        if any(word in user_input for word in ["剑", "酒", "诗"]):
            self.entity_memory["讨论过的话题"].append(user_input[:10])
    
    def _compress_memory(self):
        """压缩短期记忆到长期记忆"""
        if len(self.short_term) < 4:
            return
        
        # 构建总结提示
        history_text = ""
        for msg in self.short_term:
            role = "用户" if msg["role"] == "user" else self.character
            history_text += f"{role}：{msg['content']}\n"
        
        summary_prompt = f"""请用2-3句话总结以下对话的关键信息：

{history_text}

总结要点：
1. 讨论了什么话题？
2. 有什么重要信息？
3. 玩家表现出什么偏好？

只输出总结内容。"""
        
        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": self.model,
                    "prompt": summary_prompt,
                    "stream": False
                }
            )
            
            summary = response.json()["response"].strip()
            self.long_term.append(summary)
            
            # 清空短期记忆（保留最近2轮）
            self.short_term = self.short_term[-4:]
            
            print(f"\n[记忆已压缩] {summary}\n")
            
        except Exception as e:
            print(f"[记忆压缩失败] {e}")
    
    def get_memory_status(self) -> Dict:
        """获取记忆状态"""
        return {
            "短期记忆轮数": len(self.short_term) // 2,
            "长期记忆条数": len(self.long_term),
            "实体记忆": self.entity_memory,
            "总对话轮数": self.turn_count
        }


# 使用示例
if __name__ == "__main__":
    npc = AdvancedNPCMemory()
    
    print("=== 高级记忆 NPC 系统 ===")
    print("命令：status（查看记忆）、exit（退出）")
    print()
    
    while True:
        user_input = input("你：").strip()
        
        if user_input.lower() == 'exit':
            break
        elif user_input.lower() == 'status':
            status = npc.get_memory_status()
            print(f"\n记忆状态：{json.dumps(status, ensure_ascii=False, indent=2)}\n")
            continue
        
        reply = npc.chat(user_input)
        print(f"李白：{reply}\n")
