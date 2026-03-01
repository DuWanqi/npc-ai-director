"""
使用官方 Python 脚本 + 本地 llama.cpp 工具转换模型
"""
import os
import sys
import subprocess
from pathlib import Path

# 安装依赖
print("安装依赖...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", 
                "torch", "transformers", "sentencepiece", "protobuf", "numpy"])

# 下载官方转换脚本
scripts_to_download = [
    ("convert_hf_to_gguf.py", "https://raw.githubusercontent.com/ggerganov/llama.cpp/master/convert_hf_to_gguf.py"),
    ("gguf-py.zip", "https://github.com/ggerganov/llama.cpp/archive/refs/heads/master.zip"),
]

print()
print("下载官方转换脚本...")
for filename, url in scripts_to_download:
    if not Path(filename).exists():
        try:
            import urllib.request
            print(f"  下载 {filename}...")
            urllib.request.urlretrieve(url, filename)
            print(f"  完成")
        except Exception as e:
            print(f"  失败: {e}")

# 如果下载了 zip，解压 gguf-py
if Path("gguf-py.zip").exists() and not Path("gguf-py").exists():
    print("解压 gguf-py...")
    import zipfile
    with zipfile.ZipFile("gguf-py.zip", 'r') as zip_ref:
        # 只解压 gguf-py 文件夹
        for member in zip_ref.namelist():
            if "gguf-py" in member:
                zip_ref.extract(member)
    # 移动到当前目录
    if Path("llama.cpp-master/gguf-py").exists():
        import shutil
        shutil.move("llama.cpp-master/gguf-py", "gguf-py")
        shutil.rmtree("llama.cpp-master", ignore_errors=True)

# 安装 gguf-py
if Path("gguf-py").exists():
    print("安装 gguf-py...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "gguf-py"])

# 路径
model_dir = Path("models/npc_merged_model")
output_dir = Path("models/gguf")
output_dir.mkdir(parents=True, exist_ok=True)

fp16_path = output_dir / "npc-ai-model-fp16.gguf"
q4km_path = output_dir / "npc-ai-model-q4_k_m.gguf"

print()
print("=" * 60)
print("转换模型")
print("=" * 60)

# 检查是否有转换脚本
convert_script = Path("convert_hf_to_gguf.py")
if convert_script.exists():
    print("使用官方转换脚本...")
    try:
        result = subprocess.run([
            sys.executable, str(convert_script),
            str(model_dir),
            "--outtype", "f16",
            "--outfile", str(fp16_path)
        ], capture_output=True, text=True, timeout=600)
        
        print(result.stdout)
        if result.returncode != 0:
            print("错误:", result.stderr)
        else:
            print("✅ FP16 转换成功!")
            
            # 量化
            quantize_exe = Path("llama_cpp/llama-quantize.exe")
            if quantize_exe.exists():
                print()
                print("量化为 Q4_K_M...")
                result2 = subprocess.run([
                    str(quantize_exe),
                    str(fp16_path),
                    str(q4km_path),
                    "Q4_K_M"
                ], capture_output=True, text=True, timeout=300)
                
                print(result2.stdout)
                if result2.returncode == 0:
                    print("✅ 量化成功!")
                    print(f"模型: {q4km_path}")
                    print(f"大小: {q4km_path.stat().st_size / 1024**3:.2f} GB")
                else:
                    print("量化失败，使用 FP16 版本")
                    print(f"模型: {fp16_path}")
            
    except Exception as e:
        print(f"转换失败: {e}")
        import traceback
        traceback.print_exc()
else:
    print("错误: 找不到转换脚本")
    print("请访问: https://huggingface.co/spaces/ggml-org/gguf-my-repo")
    print("使用在线转换工具")
