"""
LLM管理器 - 支持本地Ollama和云端Gemini/GLM模型切换
"""

import os
import time
import json
import requests
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum


class ModelType(Enum):
    """模型类型枚举"""
    LOCAL = "local"
    GEMINI = "gemini"
    GLM = "glm"


@dataclass
class LLMResponse:
    """LLM响应数据类"""
    text: str
    model_type: ModelType
    model_name: str
    latency: float  # 响应时间（秒）
    tokens_used: Optional[int] = None
    error: Optional[str] = None
    
    @property
    def success(self) -> bool:
        """是否成功"""
        return self.error is None


class BaseLLMClient(ABC):
    """LLM客户端基类"""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
    
    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None, 
                 history: Optional[List[Dict]] = None, **kwargs) -> LLMResponse:
        """
        生成回复
        
        Args:
            prompt: 用户输入
            system_prompt: 系统提示
            history: 历史对话记录
            **kwargs: 额外参数
            
        Returns:
            LLMResponse对象
        """
        pass
    
    @abstractmethod
    def health_check(self) -> bool:
        """健康检查"""
        pass
    
    def _estimate_complexity(self, prompt: str) -> float:
        """
        简单估计输入复杂度 (0-1)
        
        基于以下因素：
        - 输入长度
        - 是否包含复杂关键词
        - 是否包含问题/指令
        
        Args:
            prompt: 用户输入
            
        Returns:
            复杂度分数 0-1
        """
        complexity = 0.0
        
        # 长度因子 (0-0.3)
        length = len(prompt)
        if length > 200:
            complexity += 0.3
        elif length > 100:
            complexity += 0.2
        elif length > 50:
            complexity += 0.1
        
        # 复杂关键词 (0-0.4)
        complex_keywords = [
            '为什么', '怎么', '如何', '解释', '分析', '比较', '评价',
            '推理', '逻辑', '策略', '规划', '设计', '创作',
            'write', 'explain', 'analyze', 'compare', 'evaluate',
            'reason', 'strategy', 'plan', 'design', 'create'
        ]
        for keyword in complex_keywords:
            if keyword in prompt.lower():
                complexity += 0.1
                if complexity >= 0.4:
                    break
        
        # 多句/多问题 (0-0.3)
        sentence_count = prompt.count('。') + prompt.count('？') + prompt.count('?') + prompt.count('.')
        if sentence_count > 3:
            complexity += 0.3
        elif sentence_count > 1:
            complexity += 0.15
        
        return min(complexity, 1.0)


class OllamaClient(BaseLLMClient):
    """Ollama本地模型客户端"""
    
    def __init__(self, base_url: str = "http://localhost:11434", model_name: str = "npc-model"):
        super().__init__(model_name)
        self.base_url = base_url.rstrip('/')
        self.generate_url = f"{self.base_url}/api/generate"
        self.chat_url = f"{self.base_url}/api/chat"
    
    def health_check(self) -> bool:
        """检查Ollama服务是否可用"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception:
            return False
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None,
                 history: Optional[List[Dict]] = None, **kwargs) -> LLMResponse:
        """
        使用Ollama生成回复
        
        Args:
            prompt: 用户输入
            system_prompt: 系统提示
            history: 历史对话记录
            
        Returns:
            LLMResponse对象
        """
        start_time = time.time()
        
        try:
            # 构建消息列表
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            
            if history:
                for item in history:
                    messages.append({"role": "user", "content": item.get("player_input", "")})
                    messages.append({"role": "assistant", "content": item.get("npc_response", "")})
            
            messages.append({"role": "user", "content": prompt})
            
            # 调用Ollama API
            payload = {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": kwargs.get("temperature", 0.8),
                    "num_predict": kwargs.get("max_tokens", 256),
                    "top_p": kwargs.get("top_p", 0.9),
                    "repeat_penalty": kwargs.get("repeat_penalty", 1.2),
                    "frequency_penalty": kwargs.get("frequency_penalty", 0.5),
                    "presence_penalty": kwargs.get("presence_penalty", 0.3)
                }
            }
            
            response = requests.post(self.chat_url, json=payload, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            text = result.get("message", {}).get("content", "")
            
            latency = time.time() - start_time
            
            return LLMResponse(
                text=text,
                model_type=ModelType.LOCAL,
                model_name=self.model_name,
                latency=latency,
                tokens_used=result.get("eval_count", None)
            )
            
        except requests.exceptions.ConnectionError:
            latency = time.time() - start_time
            return LLMResponse(
                text="",
                model_type=ModelType.LOCAL,
                model_name=self.model_name,
                latency=latency,
                error="无法连接到Ollama服务，请确保Ollama已启动"
            )
        except Exception as e:
            latency = time.time() - start_time
            return LLMResponse(
                text="",
                model_type=ModelType.LOCAL,
                model_name=self.model_name,
                latency=latency,
                error=f"Ollama调用失败: {str(e)}"
            )


class GeminiClient(BaseLLMClient):
    """Google Gemini API客户端"""
    
    def __init__(self, api_key: str, model: str = "gemini-2.0-flash",
                 base_url: str = "https://generativelanguage.googleapis.com/v1beta"):
        super().__init__(model)
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
    
    def health_check(self) -> bool:
        """检查API是否可用"""
        if not self.api_key:
            return False
        try:
            # 简单测试API
            test_url = f"{self.base_url}/models/{self.model_name}?key={self.api_key}"
            response = requests.get(test_url, timeout=10)
            return response.status_code == 200
        except Exception:
            return False
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None,
                 history: Optional[List[Dict]] = None, **kwargs) -> LLMResponse:
        """
        使用Gemini生成回复
        
        Args:
            prompt: 用户输入
            system_prompt: 系统提示
            history: 历史对话记录
            
        Returns:
            LLMResponse对象
        """
        start_time = time.time()
        
        if not self.api_key:
            return LLMResponse(
                text="",
                model_type=ModelType.GEMINI,
                model_name=self.model_name,
                latency=time.time() - start_time,
                error="Gemini API Key未配置"
            )
        
        try:
            # 构建内容
            contents = []
            
            # 添加历史记录
            if history:
                for item in history:
                    contents.append({
                        "role": "user",
                        "parts": [{"text": item.get("player_input", "")}]
                    })
                    contents.append({
                        "role": "model",
                        "parts": [{"text": item.get("npc_response", "")}]
                    })
            
            # 添加当前输入
            contents.append({
                "role": "user",
                "parts": [{"text": prompt}]
            })
            
            # 构建请求体
            payload = {
                "contents": contents,
                "generationConfig": {
                    "temperature": kwargs.get("temperature", 0.7),
                    "maxOutputTokens": kwargs.get("max_tokens", 1024),
                    "topP": kwargs.get("top_p", 0.95)
                }
            }
            
            # 添加系统提示（如果支持）
            if system_prompt:
                payload["systemInstruction"] = {
                    "parts": [{"text": system_prompt}]
                }
            
            # 调用API
            url = f"{self.base_url}/models/{self.model_name}:generateContent?key={self.api_key}"
            response = requests.post(url, json=payload, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            
            # 提取文本
            text = ""
            if "candidates" in result and result["candidates"]:
                candidate = result["candidates"][0]
                if "content" in candidate and "parts" in candidate["content"]:
                    for part in candidate["content"]["parts"]:
                        text += part.get("text", "")
            
            latency = time.time() - start_time
            
            # 获取token使用量
            tokens_used = None
            if "usageMetadata" in result:
                tokens_used = result["usageMetadata"].get("totalTokenCount")
            
            return LLMResponse(
                text=text,
                model_type=ModelType.GEMINI,
                model_name=self.model_name,
                latency=latency,
                tokens_used=tokens_used
            )
            
        except requests.exceptions.RequestException as e:
            latency = time.time() - start_time
            return LLMResponse(
                text="",
                model_type=ModelType.GEMINI,
                model_name=self.model_name,
                latency=latency,
                error=f"Gemini API请求失败: {str(e)}"
            )
        except Exception as e:
            latency = time.time() - start_time
            return LLMResponse(
                text="",
                model_type=ModelType.GEMINI,
                model_name=self.model_name,
                latency=latency,
                error=f"Gemini调用失败: {str(e)}"
            )


class GLMClient(BaseLLMClient):
    """智谱GLM API客户端"""
    
    def __init__(self, api_key: str, model: str = "glm-4",
                 base_url: str = "https://open.bigmodel.cn/api/paas/v4"):
        super().__init__(model)
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.chat_url = f"{self.base_url}/chat/completions"
    
    def health_check(self) -> bool:
        """检查API是否可用"""
        if not self.api_key:
            return False
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            # 简单测试 - 获取模型列表或发送空请求
            response = requests.get(
                f"{self.base_url}/models",
                headers=headers,
                timeout=10
            )
            return response.status_code in [200, 401]  # 401表示API Key有效但权限问题
        except Exception:
            return False
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None,
                 history: Optional[List[Dict]] = None, **kwargs) -> LLMResponse:
        """
        使用GLM生成回复
        
        Args:
            prompt: 用户输入
            system_prompt: 系统提示
            history: 历史对话记录
            
        Returns:
            LLMResponse对象
        """
        start_time = time.time()
        
        if not self.api_key:
            return LLMResponse(
                text="",
                model_type=ModelType.GLM,
                model_name=self.model_name,
                latency=time.time() - start_time,
                error="GLM API Key未配置"
            )
        
        try:
            # 构建消息列表
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            
            if history:
                for item in history:
                    messages.append({"role": "user", "content": item.get("player_input", "")})
                    messages.append({"role": "assistant", "content": item.get("npc_response", "")})
            
            messages.append({"role": "user", "content": prompt})
            
            # 构建请求体
            payload = {
                "model": self.model_name,
                "messages": messages,
                "temperature": kwargs.get("temperature", 0.7),
                "max_tokens": kwargs.get("max_tokens", 1024),
                "top_p": kwargs.get("top_p", 0.95)
            }
            
            # 调用API
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            response = requests.post(
                self.chat_url,
                headers=headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            
            # 提取文本
            text = ""
            if "choices" in result and result["choices"]:
                choice = result["choices"][0]
                if "message" in choice:
                    text = choice["message"].get("content", "")
            
            latency = time.time() - start_time
            
            # 获取token使用量
            tokens_used = None
            if "usage" in result:
                tokens_used = result["usage"].get("total_tokens")
            
            return LLMResponse(
                text=text,
                model_type=ModelType.GLM,
                model_name=self.model_name,
                latency=latency,
                tokens_used=tokens_used
            )
            
        except requests.exceptions.RequestException as e:
            latency = time.time() - start_time
            return LLMResponse(
                text="",
                model_type=ModelType.GLM,
                model_name=self.model_name,
                latency=latency,
                error=f"GLM API请求失败: {str(e)}"
            )
        except Exception as e:
            latency = time.time() - start_time
            return LLMResponse(
                text="",
                model_type=ModelType.GLM,
                model_name=self.model_name,
                latency=latency,
                error=f"GLM调用失败: {str(e)}"
            )


class LLMManager:
    """
    LLM管理器 - 统一管理本地和云端模型，支持自动切换
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化LLM管理器
        
        Args:
            config: 模型配置字典
        """
        self.config = config
        self.complexity_threshold = config.get('complexity_threshold', 0.5)
        
        # 初始化客户端
        self.local_client: Optional[OllamaClient] = None
        self.cloud_client: Optional[BaseLLMClient] = None
        
        self._init_clients()
    
    def _estimate_complexity(self, prompt: str) -> float:
        """
        简单估计输入复杂度 (0-1)
        
        基于以下因素：
        - 输入长度
        - 是否包含复杂关键词
        - 是否包含问题/指令
        
        Args:
            prompt: 用户输入
            
        Returns:
            复杂度分数 0-1
        """
        complexity = 0.0
        
        # 长度因子 (0-0.3)
        length = len(prompt)
        if length > 200:
            complexity += 0.3
        elif length > 100:
            complexity += 0.2
        elif length > 50:
            complexity += 0.1
        
        # 复杂关键词 (0-0.4)
        complex_keywords = [
            '为什么', '怎么', '如何', '解释', '分析', '比较', '评价',
            '推理', '逻辑', '策略', '规划', '设计', '创作',
            'write', 'explain', 'analyze', 'compare', 'evaluate',
            'reason', 'strategy', 'plan', 'design', 'create'
        ]
        for keyword in complex_keywords:
            if keyword in prompt.lower():
                complexity += 0.1
                if complexity >= 0.4:
                    break
        
        # 多句/多问题 (0-0.3)
        sentence_count = prompt.count('。') + prompt.count('？') + prompt.count('?') + prompt.count('.')
        if sentence_count > 3:
            complexity += 0.3
        elif sentence_count > 1:
            complexity += 0.15
        
        return min(complexity, 1.0)
    
    def _init_clients(self) -> None:
        """初始化模型客户端"""
        models_config = self.config.get('models', {})
        
        # 初始化本地模型
        local_config = models_config.get('local', {})
        if local_config.get('enabled', False):
            self.local_client = OllamaClient(
                base_url=local_config.get('ollama_url', 'http://localhost:11434'),
                model_name=local_config.get('model_name', 'npc-model')
            )
        
        # 初始化云模型
        cloud_config = models_config.get('cloud', {})
        provider = cloud_config.get('provider', 'gemini')
        
        if provider == 'gemini':
            gemini_config = cloud_config.get('gemini', {})
            api_key = gemini_config.get('api_key', '')
            if api_key:
                self.cloud_client = GeminiClient(
                    api_key=api_key,
                    model=gemini_config.get('model', 'gemini-2.0-flash'),
                    base_url=gemini_config.get('base_url')
                )
        elif provider == 'glm':
            glm_config = cloud_config.get('glm', {})
            api_key = glm_config.get('api_key', '')
            if api_key:
                self.cloud_client = GLMClient(
                    api_key=api_key,
                    model=glm_config.get('model', 'glm-4'),
                    base_url=glm_config.get('base_url')
                )
    
    def select_model(self, prompt: str, force_cloud: bool = False) -> Tuple[Optional[BaseLLMClient], ModelType]:
        """
        根据复杂度选择模型
        
        Args:
            prompt: 用户输入
            force_cloud: 强制使用云模型
            
        Returns:
            (客户端, 模型类型) 元组
        """
        if force_cloud and self.cloud_client:
            return self.cloud_client, self.cloud_client.model_type
        
        # 评估复杂度
        complexity = self._estimate_complexity(prompt)
        
        # 根据复杂度选择
        if complexity < self.complexity_threshold and self.local_client:
            # 检查本地模型健康状态
            if self.local_client.health_check():
                return self.local_client, ModelType.LOCAL
        
        # 使用云模型
        if self.cloud_client:
            return self.cloud_client, self.cloud_client.model_type
        
        # 回退到本地模型
        if self.local_client:
            return self.local_client, ModelType.LOCAL
        
        return None, ModelType.LOCAL
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None,
                 history: Optional[List[Dict]] = None, 
                 force_cloud: bool = False,
                 **kwargs) -> LLMResponse:
        """
        生成回复，自动选择模型
        
        Args:
            prompt: 用户输入
            system_prompt: 系统提示
            history: 历史对话记录
            force_cloud: 强制使用云模型
            **kwargs: 额外参数
            
        Returns:
            LLMResponse对象
        """
        client, model_type = self.select_model(prompt, force_cloud)
        
        if client is None:
            return LLMResponse(
                text="",
                model_type=model_type,
                model_name="none",
                latency=0.0,
                error="没有可用的模型客户端"
            )
        
        # 尝试生成
        response = client.generate(prompt, system_prompt, history, **kwargs)
        
        # 如果云模型失败，回退到本地模型
        if not response.success and model_type != ModelType.LOCAL and self.local_client:
            print(f"[LLMManager] 云模型失败，回退到本地模型: {response.error}")
            response = self.local_client.generate(prompt, system_prompt, history, **kwargs)
        
        return response
    
    def get_available_models(self) -> List[str]:
        """获取可用模型列表"""
        models = []
        
        if self.local_client and self.local_client.health_check():
            models.append(f"local:{self.local_client.model_name}")
        
        if self.cloud_client:
            models.append(f"cloud:{self.cloud_client.model_name}")
        
        return models
    
    def switch_cloud_provider(self, provider: str, provider_config: Dict[str, Any]) -> bool:
        """
        切换云模型提供商
        
        Args:
            provider: 提供商名称 (gemini/glm)
            provider_config: 提供商配置
            
        Returns:
            是否切换成功
        """
        api_key = provider_config.get('api_key', '')
        if not api_key:
            return False
        
        if provider == 'gemini':
            self.cloud_client = GeminiClient(
                api_key=api_key,
                model=provider_config.get('model', 'gemini-2.0-flash'),
                base_url=provider_config.get('base_url')
            )
        elif provider == 'glm':
            self.cloud_client = GLMClient(
                api_key=api_key,
                model=provider_config.get('model', 'glm-4'),
                base_url=provider_config.get('base_url')
            )
        else:
            return False
        
        return True
