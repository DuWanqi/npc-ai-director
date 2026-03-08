"""
导演系统模块 - 负责剧本管理和NPC调度
"""

import os
import json
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime


class Character:
    """角色类"""
    
    def __init__(self, character_id: str, data: Dict[str, Any]):
        """
        初始化角色
        
        Args:
            character_id: 角色ID
            data: 角色数据字典
        """
        self.id = character_id
        self.name = data.get("name", character_id)
        self.title = data.get("title", "")
        self.personality = data.get("personality", [])
        self.speech_patterns = data.get("speech_patterns", [])
        self.background = data.get("background", "")
        self.secrets = data.get("secrets", [])
        self.relationships = data.get("relationships", {})
        self.knowledge = data.get("knowledge", [])
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": self.id,
            "name": self.name,
            "title": self.title,
            "personality": self.personality,
            "speech_patterns": self.speech_patterns,
            "background": self.background,
            "secrets": self.secrets,
            "relationships": self.relationships,
            "knowledge": self.knowledge
        }


class Script:
    """剧本类"""
    
    def __init__(self, script_id: str, data: Dict[str, Any]):
        """
        初始化剧本
        
        Args:
            script_id: 剧本ID
            data: 剧本数据字典
        """
        self.id = script_id
        self.type = data.get("type", "default")
        self.location = data.get("location", "未知地点")
        self.time = data.get("time", "未知时间")
        self.npc_states = data.get("npc_states", {})
        self.rules = data.get("rules", [])
        self.objectives = data.get("objectives", [])
        self.fallback = data.get("fallback", {})
        self.world_info = data.get("world_info", {})
    
    def get_npc_state(self, npc_id: str) -> Dict[str, Any]:
        """获取指定NPC的状态"""
        return self.npc_states.get(npc_id, {})
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": self.id,
            "type": self.type,
            "location": self.location,
            "time": self.time,
            "npc_states": self.npc_states,
            "rules": self.rules,
            "objectives": self.objectives,
            "fallback": self.fallback,
            "world_info": self.world_info
        }


class Director:
    """导演系统类"""
    
    def __init__(self, characters_dir: str = "./characters",
                 scripts_dir: str = "./scripts"):
        """
        初始化导演系统
        
        Args:
            characters_dir: 角色配置目录
            scripts_dir: 剧本目录
        """
        self.characters_dir = Path(characters_dir)
        self.scripts_dir = Path(scripts_dir)
        
        # 缓存
        self._characters: Dict[str, Character] = {}
        self._scripts: Dict[str, Script] = {}
        
        # 当前游戏状态
        self._game_state: Dict[str, Any] = {
            "location": "未知",
            "time": "未知",
            "current_script": None
        }
        
        # 确保目录存在
        self.characters_dir.mkdir(parents=True, exist_ok=True)
        self.scripts_dir.mkdir(parents=True, exist_ok=True)
    
    def load_character(self, character_id: str) -> Optional[Character]:
        """
        加载角色配置
        
        Args:
            character_id: 角色ID
            
        Returns:
            Character对象或None
        """
        # 检查缓存
        if character_id in self._characters:
            return self._characters[character_id]
        
        # 加载文件
        character_file = self.characters_dir / f"{character_id}.json"
        
        if not character_file.exists():
            print(f"[Director] 角色文件不存在: {character_file}")
            return None
        
        try:
            with open(character_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            character = Character(character_id, data)
            self._characters[character_id] = character
            
            print(f"[Director] 已加载角色: {character.name} ({character_id})")
            return character
            
        except json.JSONDecodeError as e:
            print(f"[Director] 角色文件格式错误: {e}")
            return None
        except Exception as e:
            print(f"[Director] 加载角色失败: {e}")
            return None
    
    def load_script(self, script_id: str) -> Optional[Script]:
        """
        加载剧本
        
        Args:
            script_id: 剧本ID
            
        Returns:
            Script对象或None
        """
        # 检查缓存
        if script_id in self._scripts:
            return self._scripts[script_id]
        
        # 加载文件
        script_file = self.scripts_dir / f"{script_id}.json"
        
        if not script_file.exists():
            print(f"[Director] 剧本文件不存在: {script_file}")
            return None
        
        try:
            with open(script_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            script = Script(script_id, data)
            self._scripts[script_id] = script
            
            print(f"[Director] 已加载剧本: {script_id}")
            return script
            
        except json.JSONDecodeError as e:
            print(f"[Director] 剧本文件格式错误: {e}")
            return None
        except Exception as e:
            print(f"[Director] 加载剧本失败: {e}")
            return None
    
    def update_game_state(self, state_update: Dict[str, Any]) -> None:
        """
        更新游戏状态
        
        Args:
            state_update: 状态更新字典
        """
        self._game_state.update(state_update)
    
    def get_game_state(self) -> Dict[str, Any]:
        """获取当前游戏状态"""
        return self._game_state.copy()
    
    def generate_script_section(self, character_id: str,
                                script_id: Optional[str] = None,
                                custom_state: Optional[Dict] = None) -> str:
        """
        生成剧本截面（系统提示）
        
        Args:
            character_id: 角色ID
            script_id: 剧本ID（可选）
            custom_state: 自定义状态（可选）
            
        Returns:
            系统提示文本
        """
        # 加载角色
        character = self.load_character(character_id)
        if not character:
            return self._generate_default_prompt(character_id)
        
        # 加载剧本
        script = None
        if script_id:
            script = self.load_script(script_id)
        
        # 获取游戏状态
        game_state = custom_state or self._game_state
        location = game_state.get("location", "未知地点")
        time = game_state.get("time", "未知时间")
        
        if script:
            location = script.location or location
            time = script.time or time
        
        # 构建自然叙述式提示
        prompt_parts = []
        
        # 角色定义 - 使用自然叙述
        prompt_parts.append(f"扮演{character.name}" + (f"（{character.title}）" if character.title else "") + "。")
        
        # 背景描述
        if character.background:
            prompt_parts.append(f"{character.background}")
        
        # 性格描述 - 自然叙述
        if character.personality:
            traits = "、".join(character.personality)
            prompt_parts.append(f"你性格{traits}。")
        
        # 语言风格 - 自然叙述
        if character.speech_patterns:
            patterns = "；".join(character.speech_patterns)
            prompt_parts.append(f"说话风格：{patterns}。")
        
        # 情境描述
        prompt_parts.append(f"此刻你在{location}，时间是{time}。")
        
        # NPC状态
        if script:
            npc_state = script.get_npc_state(character_id)
            if npc_state:
                states = ", ".join([f"{k}是{v}" for k, v in npc_state.items()])
                prompt_parts.append(f"你现在的状态：{states}。")
        
        # 角色知识
        if character.knowledge:
            knowledge_text = "；".join(character.knowledge)
            prompt_parts.append(f"你{knowledge_text}。")
        
        # 对话示例（如果有）
        if hasattr(character, 'examples') and character.examples:
            prompt_parts.append("\n参考对话方式：")
            for ex in character.examples[:2]:  # 只取前2个示例
                prompt_parts.append(f"- {ex}")
        
        # 回复约束 - 简洁直接
        prompt_parts.append("\n直接回复玩家的话，不要解释、不要输出指令、不要输出格式说明。只输出角色应该说的话，2-4句即可。")
        
        return "\n".join(prompt_parts)
    
    def _generate_default_prompt(self, character_id: str) -> str:
        """生成默认提示（当角色不存在时）"""
        return f"""你是{character_id}，一个NPC角色。

【当前情境】
- 地点: 未知
- 时间: 未知

【回复要求】
- 以{character_id}的身份回复
- 保持角色一致性
- 回复简洁自然
"""
    
    def build_context(self, character_id: str,
                      script_id: Optional[str] = None,
                      include_world_info: bool = True) -> Dict[str, Any]:
        """
        构建完整上下文
        
        Args:
            character_id: 角色ID
            script_id: 剧本ID
            include_world_info: 是否包含世界信息
            
        Returns:
            上下文字典
        """
        context = {
            "character": None,
            "script": None,
            "game_state": self._game_state.copy(),
            "world_info": {}
        }
        
        # 加载角色
        character = self.load_character(character_id)
        if character:
            context["character"] = character.to_dict()
        
        # 加载剧本
        if script_id:
            script = self.load_script(script_id)
            if script:
                context["script"] = script.to_dict()
                if include_world_info:
                    context["world_info"] = script.world_info
        
        return context
    
    def list_characters(self) -> List[str]:
        """
        列出所有可用角色
        
        Returns:
            角色ID列表
        """
        characters = []
        
        if not self.characters_dir.exists():
            return characters
        
        for file_path in self.characters_dir.glob("*.json"):
            character_id = file_path.stem
            characters.append(character_id)
        
        return characters
    
    def list_scripts(self) -> List[str]:
        """
        列出所有可用剧本
        
        Returns:
            剧本ID列表
        """
        scripts = []
        
        if not self.scripts_dir.exists():
            return scripts
        
        for file_path in self.scripts_dir.glob("*.json"):
            script_id = file_path.stem
            scripts.append(script_id)
        
        return scripts
    
    def reload_character(self, character_id: str) -> Optional[Character]:
        """
        重新加载角色（用于热更新）
        
        Args:
            character_id: 角色ID
            
        Returns:
            Character对象或None
        """
        if character_id in self._characters:
            del self._characters[character_id]
        
        return self.load_character(character_id)
    
    def reload_script(self, script_id: str) -> Optional[Script]:
        """
        重新加载剧本（用于热更新）
        
        Args:
            script_id: 剧本ID
            
        Returns:
            Script对象或None
        """
        if script_id in self._scripts:
            del self._scripts[script_id]
        
        return self.load_script(script_id)
