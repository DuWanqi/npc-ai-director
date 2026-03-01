"""
使用 HuggingFace 官方方法转换模型
"""
import os
import sys
import subprocess
from pathlib import Path

# 安装依赖
print("安装转换依赖...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", 
                "transformers", "torch", "sentencepiece", "protobuf"])

# 下载官方转换脚本
convert_script = Path("convert_hf_to_gguf.py")
if not convert_script.exists():
    print("下载官方转换脚本...")
    url = "https://raw.githubusercontent.com/ggerganov/llama.cpp/master/convert_hf_to_gguf.py"
    subprocess.run(["curl", "-o", str(convert_script), url], check=True)

model_dir = Path("models/npc_merged_model")
output_path = Path("models/gguf/npc-ai-model-fp16.gguf")

print()
print("=" * 60)
print("转换模型")
print("=" * 60)
print(f"输入: {model_dir}")
print(f"输出: {output_path}")
print()

try:
    result = subprocess.run([
        sys.executable, str(convert_script),
        str(model_dir),
        "--outtype", "f16",
        "--outfile", str(output_path)
    ], capture_output=True, text=True, timeout=300)
    
    print(result.stdout)
    if result.returncode != 0:
        print("错误:", result.stderr)
        print()
        print("转换失败，使用备选方案...")
        print("请访问: https://huggingface.co/spaces/ggml-org/gguf-my-repo")
        print("手动上传 models/npc_merged_model 文件夹进行转换")
    else:
        print()
        print("✅ 转换成功!")
        print(f"文件: {output_path}")
        
except Exception as e:
    print(f"转换出错: {e}")
    print()
    print("请使用 HuggingFace 在线转换:")
    print("https://huggingface.co/spaces/ggml-org/gguf-my-repo")
