"""
NPC 数据集合并工具

功能：
1. 合并多个 JSON 数据集文件
2. 去重
3. 统计合并结果
"""

import json
import argparse
from typing import List, Dict, Any


def merge_datasets(input_files: List[str], output_file: str) -> None:
    """合并数据集"""
    print("=" * 70)
    print("NPC 数据集合并工具")
    print("=" * 70)
    
    merged_data: List[Dict] = []
    
    for file_path in input_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                merged_data.extend(data)
                print(f"✅ 成功加载 {len(data)} 条数据 from {file_path}")
        except json.JSONDecodeError as e:
            print(f"❌ JSON 格式错误 in {file_path}: {e}")
            return
        except FileNotFoundError:
            print(f"❌ 文件不存在: {file_path}")
            return
    
    # 去重（简单去重，基于 instruction 和 input）
    seen = set()
    unique_data: List[Dict] = []
    
    for item in merged_data:
        key = f"{item.get('instruction', '')}-{item.get('input', '')}"
        if key not in seen:
            seen.add(key)
            unique_data.append(item)
    
    # 保存合并后的文件
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(unique_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"❌ 保存文件失败: {e}")
        return
    
    print("\n📊 合并结果")
    print("-" * 70)
    print(f"总数据条数: {len(merged_data)}")
    print(f"去重后条数: {len(unique_data)}")
    print(f"重复数据: {len(merged_data) - len(unique_data)}")
    print(f"\n✅ 合并后的文件已保存至: {output_file}")
    
    print("\n" + "=" * 70)
    print("现在可以运行以下命令验证：")
    print(f"  python check_dataset.py {output_file}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="NPC 数据集合并工具")
    parser.add_argument("--input", nargs="+", required=True, 
                        help="输入数据集文件路径列表")
    parser.add_argument("--output", default="npc_dataset_merged.json", 
                        help="输出合并后的文件路径 (默认: npc_dataset_merged.json)")
    args = parser.parse_args()
    
    merge_datasets(args.input, args.output)


if __name__ == "__main__":
    main()
