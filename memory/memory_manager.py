"""
记忆管理模块 - JSON-based记忆存储和检索
"""

import os
import json
import time
from datetime import datetime
from typing import Dict, List, Optional, Any
from pathlib import Path


class MemoryEntry:
    """记忆条目类"""
    
    def __init__(self, player_input: str, npc_response: str,
                 emotion: Optional[str] = None, location: Optional[str] = None,
                 timestamp: Optional[str] = None, metadata: Optional[Dict] = None):
        """
        初始化记忆条目
        
        Args:
            player_input: 玩家输入
            npc_response: NPC回复
            emotion: 情绪状态
            location: 地点信息
            timestamp: 时间戳（ISO格式）
            metadata: 额外元数据
        """
        self.player_input = player_input
        self.npc_response = npc_response
        self.emotion = emotion or "neutral"
        self.location = location or "unknown"
        self.timestamp = timestamp or datetime.now().isoformat()
        self.metadata = metadata or {}
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "timestamp": self.timestamp,
            "player_input": self.player_input,
            "npc_response": self.npc_response,
            "emotion": self.emotion,
            "location": self.location,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'MemoryEntry':
        """从字典创建"""
        return cls(
            player_input=data.get("player_input", ""),
            npc_response=data.get("npc_response", ""),
            emotion=data.get("emotion"),
            location=data.get("location"),
            timestamp=data.get("timestamp"),
            metadata=data.get("metadata", {})
        )


class MemoryManager:
    """记忆管理器类"""
    
    def __init__(self, character_id: str, storage_dir: str = "./memory_storage",
                 max_history: int = 10):
        """
        初始化记忆管理器
        
        Args:
            character_id: 角色ID
            storage_dir: 存储目录
            max_history: 最大历史记录数
        """
        self.character_id = character_id
        self.storage_dir = Path(storage_dir)
        self.max_history = max_history
        self.memories: List[MemoryEntry] = []
        
        # 确保存储目录存在
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载历史记忆
        self._load_memory()
    
    def _get_memory_file(self) -> Path:
        """获取记忆文件路径"""
        return self.storage_dir / f"{self.character_id}_memory.json"
    
    def _load_memory(self) -> None:
        """从文件加载记忆"""
        memory_file = self._get_memory_file()
        
        if not memory_file.exists():
            self.memories = []
            return
        
        try:
            with open(memory_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 解析记忆条目
            if isinstance(data, list):
                self.memories = [MemoryEntry.from_dict(item) for item in data]
            elif isinstance(data, dict) and "memories" in data:
                self.memories = [MemoryEntry.from_dict(item) for item in data["memories"]]
            else:
                self.memories = []
            
            print(f"[MemoryManager] 已加载 {len(self.memories)} 条记忆: {self.character_id}")
            
        except json.JSONDecodeError as e:
            print(f"[MemoryManager] 记忆文件格式错误: {e}")
            self.memories = []
        except Exception as e:
            print(f"[MemoryManager] 加载记忆失败: {e}")
            self.memories = []
    
    def _save_memory(self) -> bool:
        """保存记忆到文件"""
        memory_file = self._get_memory_file()
        
        try:
            data = {
                "character_id": self.character_id,
                "last_updated": datetime.now().isoformat(),
                "memories": [entry.to_dict() for entry in self.memories]
            }
            
            with open(memory_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            return True
            
        except Exception as e:
            print(f"[MemoryManager] 保存记忆失败: {e}")
            return False
    
    def save_interaction(self, player_input: str, npc_response: str,
                         emotion: Optional[str] = None,
                         location: Optional[str] = None,
                         metadata: Optional[Dict] = None) -> bool:
        """
        保存交互记录
        
        Args:
            player_input: 玩家输入
            npc_response: NPC回复
            emotion: 情绪状态
            location: 地点信息
            metadata: 额外元数据
            
        Returns:
            是否保存成功
        """
        entry = MemoryEntry(
            player_input=player_input,
            npc_response=npc_response,
            emotion=emotion,
            location=location,
            metadata=metadata
        )
        
        self.memories.append(entry)
        
        # 限制历史记录数量
        if len(self.memories) > self.max_history * 2:
            # 保留最近的记录
            self.memories = self.memories[-self.max_history:]
        
        return self._save_memory()
    
    def get_recent(self, n: int = 10) -> List[MemoryEntry]:
        """
        获取最近的N条记忆
        
        Args:
            n: 获取数量
            
        Returns:
            记忆条目列表
        """
        return self.memories[-n:] if self.memories else []
    
    def get_recent_dicts(self, n: int = 10) -> List[Dict[str, Any]]:
        """
        获取最近的N条记忆（字典格式）
        
        Args:
            n: 获取数量
            
        Returns:
            记忆字典列表
        """
        return [entry.to_dict() for entry in self.get_recent(n)]
    
    def get_all_memories(self) -> List[MemoryEntry]:
        """获取所有记忆"""
        return self.memories.copy()
    
    def clear_memory(self) -> bool:
        """
        清空记忆
        
        Returns:
            是否清空成功
        """
        self.memories = []
        return self._save_memory()
    
    def search_memories(self, keyword: str) -> List[MemoryEntry]:
        """
        搜索记忆（简单关键词匹配）
        
        Args:
            keyword: 关键词
            
        Returns:
            匹配的记忆条目列表
        """
        keyword = keyword.lower()
        results = []
        
        for entry in self.memories:
            if (keyword in entry.player_input.lower() or
                keyword in entry.npc_response.lower()):
                results.append(entry)
        
        return results
    
    def get_summary(self) -> Dict[str, Any]:
        """
        获取记忆摘要
        
        Returns:
            摘要信息字典
        """
        if not self.memories:
            return {
                "character_id": self.character_id,
                "total_interactions": 0,
                "first_interaction": None,
                "last_interaction": None
            }
        
        return {
            "character_id": self.character_id,
            "total_interactions": len(self.memories),
            "first_interaction": self.memories[0].timestamp,
            "last_interaction": self.memories[-1].timestamp,
            "unique_locations": list(set(entry.location for entry in self.memories)),
            "emotion_distribution": self._get_emotion_distribution()
        }
    
    def _get_emotion_distribution(self) -> Dict[str, int]:
        """获取情绪分布"""
        distribution = {}
        for entry in self.memories:
            emotion = entry.emotion or "neutral"
            distribution[emotion] = distribution.get(emotion, 0) + 1
        return distribution
    
    def export_to_markdown(self, output_path: Optional[str] = None) -> str:
        """
        导出记忆为Markdown格式
        
        Args:
            output_path: 输出文件路径
            
        Returns:
            Markdown内容
        """
        lines = [
            f"# NPC记忆档案 - {self.character_id}",
            "",
            f"**总交互次数**: {len(self.memories)}",
            f"**最后更新**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "",
            "## 对话历史",
            ""
        ]
        
        for i, entry in enumerate(self.memories, 1):
            dt = datetime.fromisoformat(entry.timestamp)
            lines.extend([
                f"### 记录 {i} - {dt.strftime('%Y-%m-%d %H:%M')}",
                "",
                f"**地点**: {entry.location}",
                f"**情绪**: {entry.emotion}",
                "",
                "**玩家**: " + entry.player_input,
                "",
                "**NPC**: " + entry.npc_response,
                "",
                "---",
                ""
            ])
        
        markdown = "\n".join(lines)
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(markdown)
        
        return markdown
