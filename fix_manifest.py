"""
修复 Ollama manifest 格式
"""
import json
from pathlib import Path

manifest_file = Path.home() / ".ollama/models/manifests/registry.ollama.ai/library/npc-ai/latest"

# 读取现有 manifest
with open(manifest_file, 'r') as f:
    manifest = json.load(f)

print("当前 manifest:")
print(json.dumps(manifest, indent=2))
print()

# Ollama 需要的正确格式
correct_manifest = {
    "schemaVersion": 2,
    "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
    "config": {
        "mediaType": "application/vnd.docker.container.image.v1+json",
        "digest": "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "size": 2
    },
    "layers": manifest.get("layers", [])
}

# 写入修正后的 manifest
with open(manifest_file, 'w') as f:
    json.dump(correct_manifest, f)

print("修正后的 manifest:")
print(json.dumps(correct_manifest, indent=2))
print()
print("✅ Manifest 已修复")
print("请重启 Ollama 后再次尝试")
