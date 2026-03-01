"""
NPC 数据集质量检查脚本

功能：
1. 检查 JSON 格式是否正确
2. 检查所有必需字段是否存在
3. 检查 tool_call JSON 格式是否正确
4. 检查对话长度是否合理
5. 统计数据集信息
"""

import json
import argparse
from typing import List, Dict, Any


def check_dataset(file_path: str) -> None:
    """检查数据集质量"""
    print("=" * 60)
    print("NPC 数据集质量检查")
    print("=" * 60)
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ JSON 格式错误: {e}")
        return
    except FileNotFoundError:
        print(f"❌ 文件不存在: {file_path}")
        return
    
    print(f"✅ 成功加载 {len(data)} 条数据\n")
    
    required_fields = ["instruction", "input", "knowledge", "output"]
    knowledge_fields = ["人设", "关系", "任务要求"]
    output_fields = ["dialogue", "tool_call"]
    
    errors: List[str] = []
    warnings: List[str] = []
    
    for i, item in enumerate(data):
        idx = i + 1
        
        for field in required_fields:
            if field not in item:
                errors.append(f"第 {idx} 条: 缺少必需字段 '{field}'")
                continue
        
        if "knowledge" in item:
            for field in knowledge_fields:
                if field not in item["knowledge"]:
                    warnings.append(f"第 {idx} 条: knowledge 缺少字段 '{field}'")
        
        if "output" in item:
            for field in output_fields:
                if field not in item["output"]:
                    errors.append(f"第 {idx} 条: output 缺少必需字段 '{field}'")
                    continue
            
            if "tool_call" in item["output"]:
                try:
                    tool_call = json.loads(item["output"]["tool_call"])
                    if not isinstance(tool_call, dict):
                        errors.append(f"第 {idx} 条: tool_call 不是 JSON 对象")
                    if "tool" not in tool_call:
                        errors.append(f"第 {idx} 条: tool_call 缺少 'tool' 字段")
                    if "action" not in tool_call:
                        errors.append(f"第 {idx} 条: tool_call 缺少 'action' 字段")
                    if "target" not in tool_call:
                        errors.append(f"第 {idx} 条: tool_call 缺少 'target' 字段")
                except json.JSONDecodeError as e:
                    errors.append(f"第 {idx} 条: tool_call JSON 格式错误: {e}")
            
            if "dialogue" in item["output"]:
                dialogue_len = len(item["output"]["dialogue"])
                if dialogue_len < 10:
                    warnings.append(f"第 {idx} 条: 对话过短 ({dialogue_len} 字符)")
                if dialogue_len > 500:
                    warnings.append(f"第 {idx} 条: 对话过长 ({dialogue_len} 字符)")
    
    print("📊 数据集统计")
    print("-" * 60)
    print(f"总数据条数: {len(data)}")
    
    if errors:
        print(f"\n❌ 错误 ({len(errors)} 条):")
        for err in errors[:10]:
            print(f"  - {err}")
        if len(errors) > 10:
            print(f"  ... 还有 {len(errors) - 10} 条错误")
    else:
        print("\n✅ 没有发现错误")
    
    if warnings:
        print(f"\n⚠️  警告 ({len(warnings)} 条):")
        for warn in warnings[:10]:
            print(f"  - {warn}")
        if len(warnings) > 10:
            print(f"  ... 还有 {len(warnings) - 10} 条警告")
    else:
        print("\n✅ 没有发现警告")
    
    print("\n" + "=" * 60)
    if not errors:
        print("✅ 数据集检查通过！")
    else:
        print("❌ 数据集存在错误，请修复后再使用")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="NPC 数据集质量检查")
    parser.add_argument("file", nargs="?", default="npc_dataset_50_samples.json", 
                        help="数据集文件路径 (默认: npc_dataset_50_samples.json)")
    args = parser.parse_args()
    
    check_dataset(args.file)


if __name__ == "__main__":
    main()
