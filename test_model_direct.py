"""
直接加载 GGUF 模型进行测试，绕过 Ollama
使用 llama-cpp-python
"""
from pathlib import Path

model_path = Path("models/gguf/npc-ai-model-q4_k_m.gguf")

if not model_path.exists():
    print(f"错误: 找不到模型文件 {model_path}")
    exit(1)

print("=" * 60)
print("直接测试 GGUF 模型")
print("=" * 60)
print(f"模型: {model_path}")
print(f"大小: {model_path.stat().st_size / 1024**3:.2f} GB")
print()

try:
    from llama_cpp import Llama
    
    print("加载模型...")
    # 加载模型，限制上下文减少内存使用
    llm = Llama(
        model_path=str(model_path),
        n_ctx=512,  # 上下文长度
        verbose=False
    )
    
    print("模型加载成功!")
    print()
    
    # 测试提示词
    prompt = """<|im_start|>system
你是游戏NPC AI导演系统。根据角色人设生成对话。
<|im_end|>
<|im_start|>user
你是一位来自《原神》的NPC，名叫钟离。玩家问：请问璃月港有什么好玩的？
<|im_end|>
<|im_start|>assistant
"""
    
    print("测试提示词:")
    print("角色: 原神 - 钟离")
    print("玩家问题: 请问璃月港有什么好玩的？")
    print()
    print("模型生成中...")
    print("-" * 60)
    
    output = llm(
        prompt,
        max_tokens=200,
        temperature=0.7,
        stop=["<|im_end|>", "<|im_start|>"]
    )
    
    print("回复:")
    print(output['choices'][0]['text'])
    print("-" * 60)
    print()
    print("✅ 模型测试成功！")
    
except ImportError:
    print("错误: llama-cpp-python 未安装")
    print("请运行: pip install llama-cpp-python")
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()
