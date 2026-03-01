"""
手动部署模型到 Ollama
绕过权限问题
"""
import os
import json
import shutil
from pathlib import Path

# 路径
gguf_file = Path("models/gguf/npc-ai-model-q4_k_m.gguf")
ollama_models_dir = Path.home() / ".ollama/models"

print("=" * 60)
print("手动部署 Ollama 模型")
print("=" * 60)
print()

if not gguf_file.exists():
    print(f"错误: 找不到 {gguf_file}")
    exit(1)

print(f"GGUF 文件: {gguf_file}")
print(f"文件大小: {gguf_file.stat().st_size / 1024**3:.2f} GB")
print()

# 检查 Ollama 目录
if not ollama_models_dir.exists():
    print(f"错误: Ollama 目录不存在 {ollama_models_dir}")
    print("请先安装 Ollama")
    exit(1)

print(f"Ollama 目录: {ollama_models_dir}")
print()

# 创建 manifests 目录
manifests_dir = ollama_models_dir / "manifests/registry.ollama.ai/library/npc-ai"
manifests_dir.mkdir(parents=True, exist_ok=True)

# 计算文件 hash
import hashlib
sha256_hash = hashlib.sha256()
with open(gguf_file, "rb") as f:
    for byte_block in iter(lambda: f.read(4096), b""):
        sha256_hash.update(byte_block)
file_hash = sha256_hash.hexdigest()

print(f"文件 SHA256: {file_hash}")
print()

# 复制文件到 blobs
blob_file = ollama_models_dir / f"blobs/sha256-{file_hash}"
if not blob_file.exists():
    print(f"复制文件到 {blob_file}...")
    try:
        shutil.copy2(gguf_file, blob_file)
        print("复制完成")
    except Exception as e:
        print(f"复制失败: {e}")
        print()
        print("请以管理员权限运行此脚本")
        exit(1)
else:
    print(f"文件已存在: {blob_file}")

# 创建 manifest
manifest = {
    "schemaVersion": 2,
    "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
    "config": {
        "mediaType": "application/vnd.docker.container.image.v1+json",
        "digest": f"sha256:{file_hash}",
        "size": 0
    },
    "layers": [
        {
            "mediaType": "application/vnd.ollama.image.model",
            "digest": f"sha256:{file_hash}",
            "size": gguf_file.stat().st_size
        }
    ]
}

manifest_file = manifests_dir / "latest"
with open(manifest_file, 'w') as f:
    json.dump(manifest, f, indent=2)

print(f"创建 manifest: {manifest_file}")
print()
print("=" * 60)
print("✅ 部署完成!")
print("=" * 60)
print()
print("现在可以运行:")
print("  ollama run npc-ai")
print()
print("如果提示模型不存在，请重启 Ollama 服务:")
print("  1. 关闭所有 Ollama 窗口")
print("  2. 重新打开 Ollama")
