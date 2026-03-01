"""
带记忆管理的对话系统
自动压缩历史，保持上下文
"""
import requests
import json

class NPCChat:
    def __init__(self, model="npc-ai", max_history=10):
        self.model = model
        self.max_history = max_history  # 保留最近N轮
        self.history = []
        self.character_knowledge = """你是《王者荣耀》中的李白。
人设：青莲剑仙，狂放不羁，喜欢喝酒作诗。
说话风格：诗意、狂傲，常用"哈哈"、"妙哉"。"""
    
    def chat(self, user_input):
        # 构建消息
        messages = [
            {"role": "system", "content": self.character_knowledge}
        ]
        
        # 添加历史（只保留最近N轮）
        messages.extend(self.history[-self.max_history:])
        
        # 添加当前输入
        messages.append({"role": "user", "content": user_input})
        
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
        
        # 保存到历史
        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": reply})
        
        return reply
    
    def get_summary(self):
        """获取对话摘要（用于长期记忆）"""
        if len(self.history) < 4:
            return "对话刚开始"
        
        # 让模型自己总结
        summary_prompt = f"""请用一句话总结以下对话的关键信息：

对话内容：
{self._format_history()}

只输出总结，不要其他内容。"""
        
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": self.model,
                "prompt": summary_prompt,
                "stream": False
            }
        )
        
        return response.json()["response"]
    
    def _format_history(self):
        """格式化历史为文本"""
        text = ""
        for msg in self.history:
            role = "用户" if msg["role"] == "user" else "角色"
            text += f"{role}：{msg['content']}\n"
        return text
    
    def clear_memory(self):
        """清空记忆"""
        self.history = []
        print("记忆已清空")


# 使用示例
if __name__ == "__main__":
    chat = NPCChat(max_history=6)  # 只保留最近6轮
    
    print("=== NPC 对话系统 ===")
    print("输入 'exit' 退出，'clear' 清空记忆，'summary' 查看总结")
    print()
    
    while True:
        user_input = input("你：").strip()
        
        if user_input.lower() == 'exit':
            break
        elif user_input.lower() == 'clear':
            chat.clear_memory()
            continue
        elif user_input.lower() == 'summary':
            print(f"\n对话总结：{chat.get_summary()}\n")
            continue
        
        reply = chat.chat(user_input)
        print(f"李白：{reply}\n")
