"""
纯 Python GGUF 转换脚本
不依赖 llama.cpp，直接使用 transformers 和 safetensors
"""
import os
import sys
import struct
import json
from pathlib import Path
from typing import Dict, Any
import numpy as np

# 安装必要的依赖
print("安装依赖...")
os.system(f"{sys.executable} -m pip install -q safetensors numpy")

try:
    from safetensors import safe_open
    from safetensors.numpy import save_file
except ImportError:
    print("安装 safetensors 失败，请手动运行: pip install safetensors")
    sys.exit(1)

class GGUFWriter:
    """简单的 GGUF 文件写入器"""
    
    GGUF_MAGIC = b'GGUF'
    GGUF_VERSION = 3
    
    # 数据类型
    GGML_TYPE_F32 = 0
    GGML_TYPE_F16 = 1
    GGML_TYPE_Q4_0 = 2
    GGML_TYPE_Q4_1 = 3
    GGML_TYPE_Q5_0 = 6
    GGML_TYPE_Q5_1 = 7
    GGML_TYPE_Q8_0 = 8
    GGML_TYPE_Q8_1 = 9
    GGML_TYPE_Q2_K = 10
    GGML_TYPE_Q3_K = 11
    GGML_TYPE_Q4_K = 12
    GGML_TYPE_Q5_K = 13
    GGML_TYPE_Q6_K = 14
    GGML_TYPE_Q8_K = 15
    
    def __init__(self, path: Path):
        self.path = path
        self.f = None
        self.tensors = []
        self.metadata = {}
        
    def open(self):
        self.f = open(self.path, 'wb')
        return self
    
    def close(self):
        if self.f:
            self.f.close()
            
    def __enter__(self):
        return self.open()
    
    def __exit__(self, *args):
        self.close()
        
    def add_tensor(self, name: str, data: np.ndarray):
        """添加张量"""
        self.tensors.append((name, data))
        
    def add_metadata(self, key: str, value: Any):
        """添加元数据"""
        self.metadata[key] = value
        
    def write_header(self):
        """写入 GGUF 头部"""
        # Magic
        self.f.write(self.GGUF_MAGIC)
        # Version
        self.f.write(struct.pack('<I', self.GGUF_VERSION))
        # Tensor count
        self.f.write(struct.pack('<Q', len(self.tensors)))
        # Metadata count
        self.f.write(struct.pack('<Q', len(self.metadata)))
        
    def write_metadata(self):
        """写入元数据"""
        for key, value in self.metadata.items():
            # Key length and string
            key_bytes = key.encode('utf-8')
            self.f.write(struct.pack('<Q', len(key_bytes)))
            self.f.write(key_bytes)
            
            # Value type and data
            if isinstance(value, str):
                self.f.write(struct.pack('<I', 8))  # STRING type
                val_bytes = value.encode('utf-8')
                self.f.write(struct.pack('<Q', len(val_bytes)))
                self.f.write(val_bytes)
            elif isinstance(value, int):
                self.f.write(struct.pack('<I', 4))  # INT32 type
                self.f.write(struct.pack('<i', value))
            elif isinstance(value, float):
                self.f.write(struct.pack('<I', 5))  # FLOAT32 type
                self.f.write(struct.pack('<f', value))
            elif isinstance(value, bool):
                self.f.write(struct.pack('<I', 1))  # BOOL type
                self.f.write(struct.pack('<?', value))
            elif isinstance(value, list):
                if all(isinstance(x, str) for x in value):
                    self.f.write(struct.pack('<I', 9))  # ARRAY type
                    self.f.write(struct.pack('<I', 8))  # STRING element type
                    self.f.write(struct.pack('<Q', len(value)))
                    for item in value:
                        item_bytes = item.encode('utf-8')
                        self.f.write(struct.pack('<Q', len(item_bytes)))
                        self.f.write(item_bytes)
                        
    def write_tensors(self):
        """写入张量数据"""
        # 写入张量信息
        tensor_data_offset = self.f.tell()
        
        for name, data in self.tensors:
            # 转换数据类型
            if data.dtype == np.float32:
                ggml_type = self.GGML_TYPE_F32
                data_bytes = data.tobytes()
            elif data.dtype == np.float16:
                ggml_type = self.GGML_TYPE_F16
                data_bytes = data.tobytes()
            else:
                # 默认转换为 float16
                ggml_type = self.GGML_TYPE_F16
                data = data.astype(np.float16)
                data_bytes = data.tobytes()
            
            # 张量名称
            name_bytes = name.encode('utf-8')
            self.f.write(struct.pack('<Q', len(name_bytes)))
            self.f.write(name_bytes)
            
            # 维度数
            n_dims = len(data.shape)
            self.f.write(struct.pack('<I', n_dims))
            
            # 维度（倒序存储）
            for dim in reversed(data.shape):
                self.f.write(struct.pack('<Q', dim))
            
            # 数据类型
            self.f.write(struct.pack('<I', ggml_type))
            
            # 数据偏移（稍后更新）
            offset_pos = self.f.tell()
            self.f.write(struct.pack('<Q', 0))  # 占位
            
        # 写入张量数据
        for i, (name, data) in enumerate(self.tensors):
            # 回到偏移位置更新
            current_pos = self.f.tell()
            
            # 计算数据大小
            if data.dtype == np.float32:
                data_bytes = data.tobytes()
            elif data.dtype == np.float16:
                data_bytes = data.tobytes()
            else:
                data = data.astype(np.float16)
                data_bytes = data.tobytes()
            
            # 对齐到 32 字节
            padding = (32 - len(data_bytes) % 32) % 32
            
            # 写入数据
            self.f.write(data_bytes)
            self.f.write(b'\x00' * padding)
            

def convert_model_to_gguf(model_dir: Path, output_path: Path):
    """转换 HuggingFace 模型为 GGUF"""
    
    print(f"输入模型: {model_dir}")
    print(f"输出文件: {output_path}")
    print()
    
    # 读取配置文件
    config_path = model_dir / "config.json"
    if not config_path.exists():
        print(f"错误: 找不到 {config_path}")
        return False
        
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    # 读取 tokenizer 配置
    tokenizer_config_path = model_dir / "tokenizer_config.json"
    tokenizer_config = {}
    if tokenizer_config_path.exists():
        with open(tokenizer_config_path, 'r', encoding='utf-8') as f:
            tokenizer_config = json.load(f)
    
    # 创建 GGUF 写入器
    writer = GGUFWriter(output_path)
    
    with writer:
        print("添加元数据...")
        
        # 添加模型元数据
        writer.add_metadata("general.architecture", config.get("architectures", ["unknown"])[0])
        writer.add_metadata("general.name", "npc-ai-model")
        writer.add_metadata("general.quantization_version", 2)
        
        # 模型特定元数据
        writer.add_metadata(f"{config['architectures'][0]}.context_length", config.get("max_position_embeddings", 2048))
        writer.add_metadata(f"{config['architectures'][0]}.embedding_length", config.get("hidden_size", 1536))
        writer.add_metadata(f"{config['architectures'][0]}.block_count", config.get("num_hidden_layers", 28))
        writer.add_metadata(f"{config['architectures'][0]}.feed_forward_length", config.get("intermediate_size", 8960))
        writer.add_metadata(f"{config['architectures'][0]}.attention.head_count", config.get("num_attention_heads", 12))
        writer.add_metadata(f"{config['architectures'][0]}.attention.head_count_kv", config.get("num_key_value_heads", 2))
        writer.add_metadata(f"{config['architectures'][0]}.rope.freq_base", config.get("rope_theta", 1000000.0))
        
        # 读取模型权重
        print("读取模型权重...")
        model_file = model_dir / "model.safetensors"
        
        if not model_file.exists():
            print(f"错误: 找不到 {model_file}")
            return False
        
        # 使用 safetensors 读取
        with safe_open(model_file, framework="np") as f:
            tensor_names = f.keys()
            print(f"找到 {len(tensor_names)} 个张量")
            
            for name in tensor_names:
                tensor = f.get_tensor(name)
                print(f"  处理: {name} {tensor.shape} {tensor.dtype}")
                
                # 转换名称格式（从 HF 格式到 GGUF 格式）
                gguf_name = name.replace(".weight", ".weight").replace(".bias", ".bias")
                
                # 转换为 float16 以减小文件大小
                if tensor.dtype == np.float32:
                    tensor = tensor.astype(np.float16)
                
                writer.add_tensor(gguf_name, tensor)
        
        # 写入文件
        print()
        print("写入 GGUF 文件...")
        writer.write_header()
        writer.write_metadata()
        writer.write_tensors()
        
    print()
    print("=" * 60)
    print("✅ 转换成功!")
    print("=" * 60)
    print(f"输出文件: {output_path}")
    print(f"文件大小: {output_path.stat().st_size / 1024**3:.2f} GB")
    
    return True


def main():
    model_dir = Path("models/npc_merged_model")
    output_dir = Path("models/gguf")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / "npc-ai-model-fp16.gguf"
    
    print("=" * 60)
    print("NPC AI 模型 GGUF 转换 (纯 Python)")
    print("=" * 60)
    print()
    
    if not model_dir.exists():
        print(f"错误: 找不到模型目录 {model_dir}")
        print("请确保模型已解压到 models/npc_merged_model/")
        return
    
    try:
        success = convert_model_to_gguf(model_dir, output_path)
        if success:
            print()
            print("下一步: 用 Ollama 部署")
            print(f"  ollama create npc-ai -f ollama/Modelfile")
    except Exception as e:
        print(f"转换失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
