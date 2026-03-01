"""
下载 llama.cpp 官方转换工具并转换模型
"""
import os
import sys
import urllib.request
import zipfile
from pathlib import Path
import subprocess

# 配置
LLAMA_VERSION = "b4521"
DOWNLOAD_URL = f"https://github.com/ggerganov/llama.cpp/releases/download/{LLAMA_VERSION}/llama-{LLAMA_VERSION}-bin-win-avx2-x64.zip"
ZIP_FILE = Path("llama_cpp.zip")
EXTRACT_DIR = Path("llama_cpp")

def download_file(url, output_path):
    """下载文件"""
    print(f"下载: {url}")
    try:
        urllib.request.urlretrieve(url, output_path)
        print(f"下载完成: {output_path}")
        return True
    except Exception as e:
        print(f"下载失败: {e}")
        return False

def extract_zip(zip_path, extract_to):
    """解压文件"""
    print(f"解压: {zip_path}")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"解压完成: {extract_to}")
        return True
    except Exception as e:
        print(f"解压失败: {e}")
        return False

def find_convert_tool(extract_dir):
    """查找转换工具"""
    possible_names = [
        "convert-hf-to-gguf.exe",
        "llama-convert-hf-to-gguf.exe",
        "convert_hf_to_gguf.exe"
    ]
    
    for root, dirs, files in os.walk(extract_dir):
        for file in files:
            if file.lower() in [n.lower() for n in possible_names]:
                return Path(root) / file
    return None

def main():
    model_dir = Path("models/npc_merged_model")
    output_dir = Path("models/gguf")
    output_file = output_dir / "npc-ai-model-q4_k_m.gguf"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("下载 llama.cpp 转换工具")
    print("=" * 60)
    print()
    
    # 检查是否已下载
    convert_exe = None
    if EXTRACT_DIR.exists():
        convert_exe = find_convert_tool(EXTRACT_DIR)
    
    if not convert_exe:
        # 下载
        if not download_file(DOWNLOAD_URL, ZIP_FILE):
            print()
            print("下载失败，尝试其他版本...")
            # 尝试其他版本
            alt_urls = [
                "https://github.com/ggerganov/llama.cpp/releases/download/b4500/llama-b4500-bin-win-avx2-x64.zip",
                "https://github.com/ggerganov/llama.cpp/releases/download/b4400/llama-b4400-bin-win-avx2-x64.zip",
            ]
            for url in alt_urls:
                if download_file(url, ZIP_FILE):
                    break
            else:
                print("所有下载链接都失败了")
                print("请手动下载: https://github.com/ggerganov/llama.cpp/releases")
                return
        
        # 解压
        if not extract_zip(ZIP_FILE, EXTRACT_DIR):
            return
        
        # 查找转换工具
        convert_exe = find_convert_tool(EXTRACT_DIR)
    
    if not convert_exe:
        print("错误: 找不到转换工具")
        print("请检查解压后的文件夹")
        return
    
    print(f"找到转换工具: {convert_exe}")
    print()
    
    # 运行转换
    print("=" * 60)
    print("转换模型为 Q4_K_M 格式")
    print("=" * 60)
    print(f"输入: {model_dir}")
    print(f"输出: {output_file}")
    print()
    
    try:
        # 先转换为 FP16
        fp16_file = output_dir / "npc-ai-model-fp16.gguf"
        
        print("步骤 1: 转换为 FP16...")
        result1 = subprocess.run([
            str(convert_exe),
            str(model_dir),
            "--outtype", "f16",
            "--outfile", str(fp16_file)
        ], capture_output=True, text=True, timeout=300)
        
        if result1.returncode != 0:
            print("FP16 转换失败:")
            print(result1.stderr)
            return
        
        print("FP16 转换成功!")
        print()
        
        # 查找量化工具
        quantize_exe = convert_exe.parent / "llama-quantize.exe"
        if not quantize_exe.exists():
            quantize_exe = convert_exe.parent / "quantize.exe"
        
        if quantize_exe.exists():
            print("步骤 2: 量化为 Q4_K_M...")
            result2 = subprocess.run([
                str(quantize_exe),
                str(fp16_file),
                str(output_file),
                "Q4_K_M"
            ], capture_output=True, text=True, timeout=300)
            
            if result2.returncode == 0:
                print("量化成功!")
                print()
                print("=" * 60)
                print("✅ 转换完成!")
                print("=" * 60)
                print(f"模型文件: {output_file}")
                print(f"文件大小: {output_file.stat().st_size / 1024**3:.2f} GB")
                print()
                print("下一步: 更新 Modelfile 并重新创建 Ollama 模型")
            else:
                print("量化失败，使用 FP16 版本")
                print(f"FP16 文件: {fp16_file}")
        else:
            print("找不到量化工具，使用 FP16 版本")
            print(f"FP16 文件: {fp16_file}")
            
    except Exception as e:
        print(f"转换出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
