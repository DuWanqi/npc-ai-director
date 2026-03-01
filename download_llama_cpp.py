"""
下载 llama.cpp Windows 预编译版本
"""
import urllib.request
import zipfile
from pathlib import Path

url = "https://github.com/ggerganov/llama.cpp/releases/download/b4521/llama-b4521-bin-win-x64.zip"
output_zip = Path("llama_cpp.zip")
extract_dir = Path("llama_cpp")

print("下载 llama.cpp...")
print(f"URL: {url}")
print()

try:
    urllib.request.urlretrieve(url, output_zip)
    print(f"下载完成: {output_zip}")
    
    print("解压...")
    with zipfile.ZipFile(output_zip, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    
    print(f"解压完成: {extract_dir}")
    print()
    print("=" * 60)
    print("llama.cpp 已下载到 llama_cpp/ 文件夹")
    print("=" * 60)
    print()
    print("现在运行转换:")
    print(f"  llama_cpp\\llama-convert-hf-to-gguf.exe models\\npc_merged_model --outtype f16 --outfile models\\gguf\\npc-ai-model.gguf")
    
except Exception as e:
    print(f"下载失败: {e}")
    print()
    print("请手动下载:")
    print("1. 访问 https://github.com/ggerganov/llama.cpp/releases")
    print("2. 下载 llama-bxxxx-bin-win-x64.zip")
    print("3. 解压到项目目录")
