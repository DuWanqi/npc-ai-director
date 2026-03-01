"""
NPC 数据集自动修复工具

功能：
1. 自动补全缺失的 knowledge.任务要求 字段
2. 自动补全缺失的 output.tool_call 字段
3. 生成修复后的新文件
"""

import json
import argparse
from typing import List, Dict, Any


def auto_fix_dataset(input_path: str, output_path: str) -> None:
    """自动修复数据集"""
    print("=" * 70)
    print("NPC 数据集自动修复工具")
    print("=" * 70)
    
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ JSON 格式错误: {e}")
        return
    except FileNotFoundError:
        print(f"❌ 文件不存在: {input_path}")
        return
    
    print(f"✅ 成功加载 {len(data)} 条数据\n")
    
    fixed_count = 0
    fixed_data: List[Dict] = []
    
    for i, item in enumerate(data):
        idx = i + 1
        fixed_item = item.copy()
        item_fixed = False
        
        # 修复 knowledge.任务要求
        if "knowledge" in fixed_item:
            if "任务要求" not in fixed_item["knowledge"]:
                # 从 instruction 中提取或生成默认值
                fixed_item["knowledge"]["任务要求"] = "回应要符合角色人设"
                item_fixed = True
        
        # 修复 output.tool_call
        if "output" in fixed_item:
            if "tool_call" not in fixed_item["output"]:
                # 生成一个默认的 tool_call
                fixed_item["output"]["tool_call"] = "{\"tool\":\"无\",\"action\":\"无\",\"target\":\"无\"}"
                item_fixed = True
            else:
                # 检查 tool_call 是否是有效的 JSON
                try:
                    json.loads(fixed_item["output"]["tool_call"])
                except json.JSONDecodeError:
                    # 修复无效的 JSON
                    fixed_item["output"]["tool_call"] = "{\"tool\":\"无\",\"action\":\"无\",\"target\":\"无\"}"
                    item_fixed = True
        
        if item_fixed:
            fixed_count += 1
        
        fixed_data.append(fixed_item)
    
    # 保存修复后的文件
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(fixed_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"❌ 保存文件失败: {e}")
        return
    
    print("📊 修复结果")
    print("-" * 70)
    print(f"总数据条数: {len(data)}")
    print(f"修复的数据条数: {fixed_count}")
    print(f"完好的数据条数: {len(data) - fixed_count}")
    print(f"\n✅ 修复后的文件已保存至: {output_path}")
    
    print("\n" + "=" * 70)
    print("现在可以运行以下命令验证修复结果：")
    print(f"  python check_dataset.py {output_path}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="NPC 数据集自动修复工具")
    parser.add_argument("input", nargs="?", default="npc_dataset_50_samples.json",
                        help="输入数据集文件路径 (默认: npc_dataset_50_samples.json)")
    parser.add_argument("output", nargs="?", default="npc_dataset_fixed.json",
                        help="输出修复后的文件路径 (默认: npc_dataset_fixed.json)")
    args = parser.parse_args()
    
    auto_fix_dataset(args.input, args.output)


if __name__ == "__main__":
    main()
