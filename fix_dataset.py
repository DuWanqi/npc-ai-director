"""
NPC 数据集修复工具

功能：
1. 检查所有必需字段
2. 列出所有有问题的数据
3. 提供修复建议
"""

import json
import argparse
from typing import List, Dict, Any


def analyze_dataset(file_path: str) -> None:
    """分析数据集并报告问题"""
    print("=" * 70)
    print("NPC 数据集分析工具")
    print("=" * 70)
    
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
    
    issues: List[Dict] = []
    
    for i, item in enumerate(data):
        idx = i + 1
        item_issues = []
        
        for field in required_fields:
            if field not in item:
                item_issues.append(f"缺少字段 '{field}'")
        
        if "knowledge" in item:
            for field in knowledge_fields:
                if field not in item["knowledge"]:
                    item_issues.append(f"knowledge 缺少 '{field}'")
        
        if "output" in item:
            for field in output_fields:
                if field not in item["output"]:
                    item_issues.append(f"output 缺少 '{field}'")
            
            if "tool_call" in item["output"]:
                try:
                    json.loads(item["output"]["tool_call"])
                except json.JSONDecodeError:
                    item_issues.append("tool_call JSON 格式错误")
        
        if item_issues:
            issues.append({
                "index": idx,
                "issues": item_issues,
                "item": item
            })
    
    print("📊 分析结果")
    print("-" * 70)
    print(f"总数据条数: {len(data)}")
    print(f"有问题的数据: {len(issues)} 条")
    print(f"完好的数据: {len(data) - len(issues)} 条")
    
    if issues:
        print(f"\n❌ 问题详情（前 20 条）:")
        print("-" * 70)
        for issue in issues[:20]:
            print(f"\n第 {issue['index']} 条:")
            for prob in issue['issues']:
                print(f"  - {prob}")
            if 'instruction' in issue['item']:
                print(f"  角色: {issue['item']['instruction'][:50]}...")
        
        if len(issues) > 20:
            print(f"\n... 还有 {len(issues) - 20} 条有问题的数据")
    else:
        print("\n✅ 完美！所有数据格式正确！")
    
    print("\n" + "=" * 70)
    if not issues:
        print("✅ 数据集检查通过，可以用于微调！")
    else:
        print("❌ 请修复上述问题后再使用")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="NPC 数据集分析工具")
    parser.add_argument("file", nargs="?", default="npc_dataset_50_samples.json",
                        help="数据集文件路径 (默认: npc_dataset_50_samples.json)")
    args = parser.parse_args()
    
    analyze_dataset(args.file)


if __name__ == "__main__":
    main()
