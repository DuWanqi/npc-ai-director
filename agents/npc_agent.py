"""
NPC Agent模块 - 处理NPC对话逻辑
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass

from director.director import Director
from memory.memory_manager import MemoryManager
from models.llm_manager import LLMManager, LLMResponse


@dataclass
class NPCResponse:
    """NPC响应数据类"""
    text: str
    character_id: str
    character_name: str
    model_used: str
    latency: float
    memory_used: int
    success: bool
    error: Optional[str] = None


class NPCAgent:
    """NPC Agent类"""
    
    def __init__(self, character_id: str,
                 director: Director,
                 llm_manager: LLMManager,
                 memory_manager: Optional[MemoryManager] = None,
                 script_id: Optional[str] = None):
        """
        初始化NPC Agent
        
        Args:
            character_id: 角色ID
            director: 导演系统实例
            llm_manager: LLM管理器实例
            memory_manager: 记忆管理器实例（可选）
            script_id: 剧本ID（可选）
        """
        self.character_id = character_id
        self.director = director
        self.llm_manager = llm_manager
        self.memory_manager = memory_manager
        self.script_id = script_id
        
        # 加载角色信息
        character = self.director.load_character(character_id)
        self.character_name = character.name if character else character_id
        
        # 当前游戏状态
        self._current_location = "未知"
        self._current_emotion = "neutral"
    
    def respond(self, player_input: str,
                game_state: Optional[Dict[str, Any]] = None,
                force_cloud: bool = False) -> NPCResponse:
        """
        处理玩家输入并生成回复
        
        Args:
            player_input: 玩家输入
            game_state: 游戏状态（可选）
            force_cloud: 强制使用云模型
            
        Returns:
            NPCResponse对象
        """
        # 1. 更新游戏状态
        if game_state:
            self.director.update_game_state(game_state)
            self._current_location = game_state.get("location", self._current_location)
        
        # 2. 检索记忆
        memories = []
        memory_count = 0
        if self.memory_manager:
            memories = self.memory_manager.get_recent_dicts(
                self.memory_manager.max_history
            )
            memory_count = len(memories)
        
        # 3. 获取剧本截面（系统提示）
        system_prompt = self.director.generate_script_section(
            character_id=self.character_id,
            script_id=self.script_id,
            custom_state=game_state
        )
        
        # 4. 调用LLM生成回复
        llm_response = self.llm_manager.generate(
            prompt=player_input,
            system_prompt=system_prompt,
            history=memories,
            force_cloud=force_cloud
        )
        
        # 5. 检查生成结果
        if not llm_response.success:
            return NPCResponse(
                text="",
                character_id=self.character_id,
                character_name=self.character_name,
                model_used=f"{llm_response.model_type.value}:{llm_response.model_name}",
                latency=llm_response.latency,
                memory_used=memory_count,
                success=False,
                error=llm_response.error
            )
        
        # 6. 存储交互到记忆
        if self.memory_manager:
            self.memory_manager.save_interaction(
                player_input=player_input,
                npc_response=llm_response.text,
                emotion=self._current_emotion,
                location=self._current_location,
                metadata={
                    "model_used": llm_response.model_name,
                    "model_type": llm_response.model_type.value,
                    "latency": llm_response.latency
                }
            )
        
        # 7. 返回格式化响应
        return NPCResponse(
            text=llm_response.text,
            character_id=self.character_id,
            character_name=self.character_name,
            model_used=f"{llm_response.model_type.value}:{llm_response.model_name}",
            latency=llm_response.latency,
            memory_used=memory_count,
            success=True
        )
    
    def get_memory_summary(self) -> Dict[str, Any]:
        """
        获取记忆摘要
        
        Returns:
            摘要信息字典
        """
        if not self.memory_manager:
            return {"error": "记忆管理器未初始化"}
        
        return self.memory_manager.get_summary()
    
    def clear_memory(self) -> bool:
        """
        清空记忆
        
        Returns:
            是否成功
        """
        if not self.memory_manager:
            return False
        
        return self.memory_manager.clear_memory()
    
    def set_script(self, script_id: Optional[str]) -> bool:
        """
        设置当前剧本
        
        Args:
            script_id: 剧本ID
            
        Returns:
            是否设置成功
        """
        if script_id is None:
            self.script_id = None
            return True
        
        # 验证剧本存在
        script = self.director.load_script(script_id)
        if script:
            self.script_id = script_id
            return True
        
        return False
    
    def update_state(self, state_update: Dict[str, Any]) -> None:
        """
        更新NPC状态
        
        Args:
            state_update: 状态更新字典
        """
        if "location" in state_update:
            self._current_location = state_update["location"]
        if "emotion" in state_update:
            self._current_emotion = state_update["emotion"]
        
        # 同步到导演系统
        self.director.update_game_state(state_update)
    
    def get_character_info(self) -> Dict[str, Any]:
        """
        获取角色信息
        
        Returns:
            角色信息字典
        """
        character = self.director.load_character(self.character_id)
        if character:
            return character.to_dict()
        
        return {
            "id": self.character_id,
            "name": self.character_name,
            "error": "角色信息未找到"
        }
    
    def export_memory(self, output_path: Optional[str] = None) -> str:
        """
        导出记忆
        
        Args:
            output_path: 输出文件路径
            
        Returns:
            Markdown格式的记忆内容
        """
        if not self.memory_manager:
            return "记忆管理器未初始化"
        
        return self.memory_manager.export_to_markdown(output_path)


class NPCAgentFactory:
    """NPC Agent工厂类"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化工厂
        
        Args:
            config: 配置字典
        """
        self.config = config
        
        # 初始化导演系统
        director_config = config.get('director', {})
        self.director = Director(
            characters_dir=config.get('npc', {}).get('characters_dir', './characters'),
            scripts_dir=director_config.get('scripts_dir', './scripts')
        )
        
        # 初始化LLM管理器
        self.llm_manager = LLMManager(config)
        
        # 记忆配置
        self.memory_config = config.get('memory', {})
    
    def create_agent(self, character_id: str,
                     script_id: Optional[str] = None,
                     enable_memory: bool = True) -> NPCAgent:
        """
        创建NPC Agent
        
        Args:
            character_id: 角色ID
            script_id: 剧本ID（可选）
            enable_memory: 是否启用记忆
            
        Returns:
            NPCAgent实例
        """
        # 创建记忆管理器
        memory_manager = None
        if enable_memory:
            memory_manager = MemoryManager(
                character_id=character_id,
                storage_dir=self.memory_config.get('storage_dir', './memory_storage'),
                max_history=self.memory_config.get('max_history', 10)
            )
        
        return NPCAgent(
            character_id=character_id,
            director=self.director,
            llm_manager=self.llm_manager,
            memory_manager=memory_manager,
            script_id=script_id
        )
    
    def list_available_characters(self) -> List[str]:
        """
        列出可用角色
        
        Returns:
            角色ID列表
        """
        return self.director.list_characters()
    
    def list_available_scripts(self) -> List[str]:
        """
        列出可用剧本
        
        Returns:
            剧本ID列表
        """
        return self.director.list_scripts()
    
    def get_available_models(self) -> List[str]:
        """
        获取可用模型列表
        
        Returns:
            模型名称列表
        """
        return self.llm_manager.get_available_models()
