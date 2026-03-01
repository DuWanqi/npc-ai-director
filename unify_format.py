"""
NPC 数据集格式统一工具

功能：
1. 将所有数据统一为原始格式
2. 去掉多余字段（rule_execute、可讲、不可讲、必须说谎）
3. 把信息整合到 人设 和 任务要求 里
"""

import json
import argparse
from typing import List, Dict, Any


def unify_format(input_path: str, output_path: str) -> None:
    """统一数据集格式"""
    print("=" * 70)
    print("NPC 数据集格式统一工具")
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
    
    unified_data: List[Dict] = []
    modified_count = 0
    
    for i, item in enumerate(data):
        idx = i + 1
        unified_item = item.copy()
        modified = False
        
        # 处理 knowledge
        if "knowledge" in unified_item:
            k = unified_item["knowledge"]
            
            # 把 可讲、不可讲、必须说谎 整合到 任务要求
            extra_info = []
            if "可讲" in k:
                extra_info.append(f"可讲内容：{k['可讲']}")
                del k["可讲"]
                modified = True
            if "不可讲" in k:
                extra_info.append(f"不可讲内容：{k['不可讲']}")
                del k["不可讲"]
                modified = True
            if "必须说谎" in k:
                extra_info.append(f"必须说谎：{k['必须说谎']}")
                del k["必须说谎"]
                modified = True
            
            # 更新任务要求
            if extra_info:
                if "任务要求" in k:
                    k["任务要求"] = f"{k['任务要求']}；{'; '.join(extra_info)}"
                else:
                    k["任务要求"] = "; ".join(extra_info)
        
        # 处理 output
        if "output" in unified_item:
            o = unified_item["output"]
            
            # 去掉 rule_execute
            if "rule_execute" in o:
                del o["rule_execute"]
                modified = True
            
            # 确保 tool_call 存在
            if "tool_call" not in o:
                o["tool_call"] = "{\"tool\":\"无\",\"action\":\"无\",\"target\":\"无\"}"
                modified = True
        
        if modified:
            modified_count += 1
        
        unified_data.append(unified_item)
    
    # 保存统一后的文件
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(unified_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"❌ 保存文件失败: {e}")
        return
    
    print("📊 统一结果")
    print("-" * 70)
    print(f"总数据条数: {len(data)}")
    print(f"修改的数据条数: {modified_count}")
    print(f"保持原样条数: {len(data) - modified_count}")
    print(f"\n✅ 统一后的文件已保存至: {output_path}")
    
    print("\n" + "=" * 70)
    print("现在可以运行以下命令验证：")
    print(f"  python check_dataset.py {output_path}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="NPC 数据集格式统一工具")
    parser.add_argument("input", nargs="?", default="npc_dataset_fixed.json",
                        help="输入数据集文件路径 (默认: npc_dataset_fixed.json)")
    parser.add_argument("output", nargs="?", default="npc_dataset_final.json",
                        help="输出统一后的文件路径 (默认: npc_dataset_final.json)")
    args = parser.parse_args()
    
    unify_format(args.input, args.output)


if __name__ == "__main__":
    main()
