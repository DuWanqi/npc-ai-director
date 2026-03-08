"""
配置管理模块 - 加载和验证配置文件
"""

import os
import re
import yaml
from typing import Dict, Any, Optional
from pathlib import Path


class Config:
    """配置管理类"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化配置
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self._config: Dict[str, Any] = {}
        self._load_config()
    
    def _load_config(self) -> None:
        """加载配置文件并处理环境变量"""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"配置文件不存在: {self.config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 替换环境变量 ${VAR} 或 ${VAR:default}
        content = self._substitute_env_vars(content)
        
        # 解析YAML
        self._config = yaml.safe_load(content)
        
        # 验证配置
        self._validate_config()
    
    def _substitute_env_vars(self, content: str) -> str:
        """
        替换配置文件中的环境变量
        
        支持格式:
        - ${VAR} - 直接替换
        - ${VAR:default} - 带默认值
        
        Args:
            content: 配置文件内容
            
        Returns:
            替换后的内容
        """
        pattern = r'\$\{([^}:]+)(?::([^}]*))?\}'
        
        def replacer(match):
            var_name = match.group(1)
            default_val = match.group(2) if match.group(2) else ""
            return os.environ.get(var_name, default_val)
        
        return re.sub(pattern, replacer, content)
    
    def _validate_config(self) -> None:
        """验证配置完整性"""
        required_sections = ['npc', 'models', 'memory', 'director']
        for section in required_sections:
            if section not in self._config:
                raise ValueError(f"配置缺少必要部分: {section}")
        
        # 验证NPC配置
        npc_config = self._config.get('npc', {})
        if 'default_character' not in npc_config:
            raise ValueError("配置缺少 npc.default_character")
        
        # 验证模型配置
        models_config = self._config.get('models', {})
        if 'local' not in models_config and 'cloud' not in models_config:
            raise ValueError("配置至少需要一个模型配置 (local 或 cloud)")
        
        # 验证云模型配置
        if 'cloud' in models_config:
            cloud_config = models_config['cloud']
            provider = cloud_config.get('provider', 'gemini')
            if provider not in cloud_config:
                raise ValueError(f"云模型提供商 '{provider}' 的配置不存在")
            
            provider_config = cloud_config[provider]
            if 'api_key' not in provider_config or not provider_config['api_key']:
                # 不抛出错误，允许空API Key（将回退到本地模型）
                pass
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置项，支持点号分隔的路径
        
        Args:
            key: 配置键，如 "models.local.ollama_url"
            default: 默认值
            
        Returns:
            配置值
        """
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_npc_config(self) -> Dict[str, Any]:
        """获取NPC配置"""
        return self._config.get('npc', {})
    
    def get_models_config(self) -> Dict[str, Any]:
        """获取模型配置"""
        return self._config.get('models', {})
    
    def get_memory_config(self) -> Dict[str, Any]:
        """获取记忆配置"""
        return self._config.get('memory', {})
    
    def get_director_config(self) -> Dict[str, Any]:
        """获取导演系统配置"""
        return self._config.get('director', {})
    
    def get_complexity_threshold(self) -> float:
        """获取复杂度阈值"""
        return self._config.get('complexity_threshold', 0.5)
    
    @property
    def raw_config(self) -> Dict[str, Any]:
        """获取原始配置字典"""
        return self._config.copy()


# 全局配置实例
_config_instance: Optional[Config] = None


def get_config(config_path: str = "config.yaml") -> Config:
    """
    获取全局配置实例（单例模式）
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        Config实例
    """
    global _config_instance
    if _config_instance is None:
        _config_instance = Config(config_path)
    return _config_instance


def reload_config(config_path: str = "config.yaml") -> Config:
    """
    重新加载配置
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        新的Config实例
    """
    global _config_instance
    _config_instance = Config(config_path)
    return _config_instance
