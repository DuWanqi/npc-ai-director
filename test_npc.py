"""
测试 NPC AI 模型
"""
import subprocess

# 测试提示词
test_prompt = """你是一位来自《原神》的NPC，名叫钟离。你的身份是璃月的岩神，性格沉稳内敛，喜欢用古语说话。

玩家问：请问璃月港有什么好玩的？

请用符合你角色人设的方式回答。"""

print("=" * 60)
print("测试 NPC AI 模型")
print("=" * 60)
print()
print("提示词:")
print(test_prompt)
print()
print("=" * 60)
print("模型回复:")
print("=" * 60)
print()

# 运行 Ollama
result = subprocess.run(
    ["ollama", "run", "npc-ai", test_prompt],
    capture_output=True,
    text=True,
    encoding='utf-8'
)

print(result.stdout)
if result.stderr:
    print("错误:", result.stderr)
