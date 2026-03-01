import json

with open('npc_dataset_final.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
    print(f"Total entries: {len(data)}")
