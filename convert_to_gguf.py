"""
本地 GGUF 转换脚本
用于将 HuggingFace 格式的模型转换为 Ollama 可用的 GGUF 格式
"""

import os
import subprocess
import sys
from pathlib import Path


def check_llama_cpp():
    """检查 llama.cpp 是否安装"""
    try:
        result = subprocess.run(
            ["llama-quantize", "--help"],
            capture_output=True,
            text=True
        )
        return True
    except FileNotFoundError:
        return False


def install_llama_cpp_windows():
    """Windows 下安装 llama.cpp 的说明"""
    print("=" * 60)
    print("llama.cpp 未安装，请按以下步骤安装：")
    print("=" * 60)
    print()
    print("方法 1：使用预编译的二进制文件（推荐）")
    print()
    print("1. 访问 https://github.com/ggerganov/llama.cpp/releases")
    print("2. 下载最新的 llama-b#-bin-win-x64.zip")
    print("3. 解压到某个文件夹，比如 C:\\llama.cpp")
    print("4. 将该文件夹添加到系统 PATH 环境变量")
    print()
    print("方法 2：使用 Python 包")
    print()
    print("pip install llama-cpp-python")
    print()
    print("安装完成后重新运行此脚本")
    print("=" * 60)


def convert_to_gguf(model_dir, output_dir, quant_method="q4_k_m"):
    """
    将模型转换为 GGUF 格式
    
    Args:
        model_dir: HuggingFace 模型目录
        output_dir: 输出目录
        quant_method: 量化方法，默认 q4_k_m
    """
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    
    if not model_dir.exists():
        print(f"错误：模型目录不存在: {model_dir}")
        return False
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"输入模型: {model_dir}")
    print(f"输出目录: {output_dir}")
    print(f"量化方法: {quant_method}")
    print()
    
    # 首先转换为 FP16 GGUF
    fp16_path = output_dir / "model.fp16.gguf"
    
    print("步骤 1: 转换为 FP16 GGUF...")
    
    try:
        # 使用 convert_hf_to_gguf.py 脚本
        # 或者使用 llama.cpp 的 convert 工具
        
        # 检查是否有 convert_hf_to_gguf.py
        convert_script = Path("convert_hf_to_gguf.py")
        
        if convert_script.exists():
            cmd = [
                sys.executable, str(convert_script),
                str(model_dir),
                "--outtype", "f16",
                "--outfile", str(fp16_path)
            ]
        else:
            # 尝试使用 llama-cpp-python 的转换
            cmd = [
                "python", "-c",
                "from llama_cpp import convert_hf_to_gguf; convert_hf_to_gguf.main()",
                str(model_dir),
                "--outtype", "f16",
                "--outfile", str(fp16_path)
            ]
        
        print(f"执行命令: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=True)
        print("FP16 转换成功！")
        
    except Exception as e:
        print(f"FP16 转换失败: {e}")
        print()
        print("尝试替代方案...")
        print()
        print("请确保已安装 llama-cpp-python:")
        print("  pip install llama-cpp-python")
        return False
    
    print()
    print("步骤 2: 量化为", quant_method)
    
    quantized_path = output_dir / f"model.{quant_method}.gguf"
    
    try:
        cmd = [
            "llama-quantize",
            str(fp16_path),
            str(quantized_path),
            quant_method
        ]
        print(f"执行命令: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=True)
        print(f"量化成功！")
        print()
        print(f"输出文件: {quantized_path}")
        return True
        
    except Exception as e:
        print(f"量化失败: {e}")
        print()
        print("如果 llama-quantize 不可用，可以跳过量化，直接使用 FP16 模型")
        print("FP16 模型路径:", fp16_path)
        return False


def create_ollama_modelfile(gguf_path, model_name="npc-ai-director"):
    """
    创建 Ollama Modelfile
    
    Args:
        gguf_path: GGUF 模型路径
        model_name: 模型名称
    """
    modelfile_content = f"""FROM {gguf_path}

TEMPLATE \"\"\"{{{{ if .System }}}}{{{{ .System }}}}{{{{ end }}}}{{{{ if .Prompt }}}}
USER: {{{{ .Prompt }}}}{{{{ end }}}}
ASSISTANT: \"\"\"

PARAMETER stop \"USER:\"
PARAMETER stop \"ASSISTANT:\"
PARAMETER stop \"<|im_start|>\"
PARAMETER stop \"<|im_end|>\"
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER repeat_penalty 1.1

SYSTEM \"\"\"你是一个专业的 NPC AI 导演，能够根据人设和背景知识生成高质量的角色对话。\"\"\"
"""
    
    modelfile_path = Path("ollama") / "Modelfile"
    modelfile_path.write_text(modelfile_content, encoding='utf-8')
    
    print(f"Ollama Modelfile 已创建: {modelfile_path}")
    print()
    print("使用以下命令创建 Ollama 模型:")
    print(f"  cd ollama")
    print(f"  ollama create {model_name} -f Modelfile")
    print()
    print("运行模型:")
    print(f"  ollama run {model_name}")


def main():
    print("=" * 60)
    print("NPC AI 导演系统 - GGUF 转换工具")
    print("=" * 60)
    print()
    
    # 检查 llama.cpp
    if not check_llama_cpp():
        install_llama_cpp_windows()
        return
    
    print("llama.cpp 已安装！")
    print()
    
    # 配置路径
    model_dir = input("请输入 HuggingFace 模型目录路径: ").strip()
    output_dir = "npc_gguf_model"
    
    if not model_dir:
        print("使用默认模型目录: npc_merged_model")
        model_dir = "npc_merged_model"
    
    print()
    
    # 选择量化方法
    print("选择量化方法:")
    print("  1. q4_k_m (推荐，平衡速度和精度)")
    print("  2. q4_0 (最快)")
    print("  3. q5_k_m (更好的精度)")
    print("  4. q8_0 (8bit)")
    print("  5. f16 (FP16，无量化)")
    
    choice = input("请选择 (1-5，默认 1): ").strip()
    
    quant_methods = {
        "1": "q4_k_m",
        "2": "q4_0",
        "3": "q5_k_m",
        "4": "q8_0",
        "5": "f16"
    }
    
    quant_method = quant_methods.get(choice, "q4_k_m")
    
    print()
    
    # 执行转换
    success = convert_to_gguf(model_dir, output_dir, quant_method)
    
    if success:
        print()
        print("=" * 60)
        print("转换完成！")
        print("=" * 60)
        print()
        
        # 创建 Ollama Modelfile
        gguf_path = f"./{output_dir}/model.{quant_method}.gguf"
        create_ollama_modelfile(gguf_path)


if __name__ == "__main__":
    main()

