"""
NPC AI导演系统 - 单NPC对话Demo

交互式命令行演示，支持与单个NPC进行对话
"""

import os
import sys
from typing import Optional

from config import get_config
from agents.npc_agent import NPCAgentFactory, NPCResponse


class NPCDemo:
    """NPC演示类"""
    
    def __init__(self):
        """初始化Demo"""
        self.config = None
        self.factory = None
        self.agent = None
        self.running = False
        
        # 当前状态
        self.current_location = "长安城-醉仙楼"
        self.current_time = "夜晚"
        self.force_cloud = False
    
    def initialize(self) -> bool:
        """
        初始化系统
        
        Returns:
            是否初始化成功
        """
        print("=" * 60)
        print("NPC AI导演系统 - MVP演示")
        print("=" * 60)
        
        # 加载配置
        try:
            self.config = get_config("config.yaml")
            print("\n[配置] 已加载配置文件")
        except Exception as e:
            print(f"\n[错误] 加载配置失败: {e}")
            return False
        
        # 初始化工厂
        try:
            self.factory = NPCAgentFactory(self.config.raw_config)
            print("[系统] 导演系统和LLM管理器已初始化")
        except Exception as e:
            print(f"[错误] 初始化工厂失败: {e}")
            return False
        
        # 显示可用模型
        models = self.factory.get_available_models()
        if models:
            print(f"[模型] 可用模型: {', '.join(models)}")
        else:
            print("[警告] 没有可用的模型，请检查配置")
        
        # 显示可用角色
        characters = self.factory.list_available_characters()
        if characters:
            print(f"[角色] 可用角色: {', '.join(characters)}")
        else:
            print("[警告] 没有找到角色配置，将使用默认角色")
        
        # 显示可用剧本
        scripts = self.factory.list_available_scripts()
        if scripts:
            print(f"[剧本] 可用剧本: {', '.join(scripts)}")
        
        return True
    
    def create_agent(self, character_id: Optional[str] = None,
                     script_id: Optional[str] = None) -> bool:
        """
        创建NPC Agent
        
        Args:
            character_id: 角色ID（可选，默认使用配置中的默认角色）
            script_id: 剧本ID（可选）
            
        Returns:
            是否创建成功
        """
        if not self.factory:
            print("[错误] 工厂未初始化")
            return False
        
        # 获取默认角色
        if character_id is None:
            character_id = self.config.get('npc.default_character', 'libai')
        
        try:
            self.agent = self.factory.create_agent(
                character_id=character_id,
                script_id=script_id,
                enable_memory=True
            )
            
            # 设置初始状态
            self.agent.update_state({
                "location": self.current_location,
                "time": self.current_time
            })
            
            print(f"\n[Agent] 已创建NPC: {self.agent.character_name}")
            if script_id:
                print(f"[Agent] 使用剧本: {script_id}")
            
            return True
            
        except Exception as e:
            print(f"[错误] 创建Agent失败: {e}")
            return False
    
    def print_help(self) -> None:
        """打印帮助信息"""
        print("\n" + "=" * 60)
        print("可用命令:")
        print("  /help      - 显示帮助")
        print("  /exit      - 退出程序")
        print("  /reset     - 清空记忆")
        print("  /model     - 切换强制云模型模式")
        print("  /status    - 显示当前状态")
        print("  /info      - 显示角色信息")
        print("  /memory    - 显示记忆摘要")
        print("  /location  - 设置当前地点")
        print("  /time      - 设置当前时间")
        print("=" * 60 + "\n")
    
    def print_status(self) -> None:
        """打印当前状态"""
        print("\n" + "-" * 40)
        print("当前状态:")
        print(f"  NPC: {self.agent.character_name if self.agent else '未创建'}")
        print(f"  地点: {self.current_location}")
        print(f"  时间: {self.current_time}")
        print(f"  强制云模型: {'是' if self.force_cloud else '否'}")
        
        if self.agent:
            summary = self.agent.get_memory_summary()
            print(f"  记忆数量: {summary.get('total_interactions', 0)}")
        
        print("-" * 40 + "\n")
    
    def handle_command(self, command: str) -> bool:
        """
        处理特殊命令
        
        Args:
            command: 命令字符串
            
        Returns:
            是否继续运行
        """
        cmd = command.lower().strip()
        
        if cmd == "/exit" or cmd == "/quit":
            print("\n再见！")
            return False
        
        elif cmd == "/help":
            self.print_help()
        
        elif cmd == "/reset":
            if self.agent:
                self.agent.clear_memory()
                print("\n[记忆] 已清空记忆\n")
            else:
                print("\n[错误] Agent未创建\n")
        
        elif cmd == "/model":
            self.force_cloud = not self.force_cloud
            status = "开启" if self.force_cloud else "关闭"
            print(f"\n[模型] 强制云模型模式: {status}\n")
        
        elif cmd == "/status":
            self.print_status()
        
        elif cmd == "/info":
            if self.agent:
                info = self.agent.get_character_info()
                print("\n" + "-" * 40)
                print("角色信息:")
                for key, value in info.items():
                    if isinstance(value, list):
                        print(f"  {key}: {', '.join(value)}")
                    else:
                        print(f"  {key}: {value}")
                print("-" * 40 + "\n")
            else:
                print("\n[错误] Agent未创建\n")
        
        elif cmd == "/memory":
            if self.agent:
                summary = self.agent.get_memory_summary()
                print("\n" + "-" * 40)
                print("记忆摘要:")
                for key, value in summary.items():
                    print(f"  {key}: {value}")
                print("-" * 40 + "\n")
            else:
                print("\n[错误] Agent未创建\n")
        
        elif cmd.startswith("/location "):
            location = command[11:].strip()
            if location:
                self.current_location = location
                if self.agent:
                    self.agent.update_state({"location": location})
                print(f"\n[状态] 地点已设置为: {location}\n")
        
        elif cmd.startswith("/time "):
            time = command[6:].strip()
            if time:
                self.current_time = time
                if self.agent:
                    self.agent.update_state({"time": time})
                print(f"\n[状态] 时间已设置为: {time}\n")
        
        else:
            print(f"\n[未知命令] {command}")
            print("输入 /help 查看可用命令\n")
        
        return True
    
    def process_input(self, user_input: str) -> None:
        """
        处理用户输入
        
        Args:
            user_input: 用户输入
        """
        if not self.agent:
            print("\n[错误] Agent未创建，无法处理输入\n")
            return
        
        # 构建游戏状态
        game_state = {
            "location": self.current_location,
            "time": self.current_time
        }
        
        print(f"\n[{self.agent.character_name}] 思考中...")
        
        # 调用Agent生成回复
        response = self.agent.respond(
            player_input=user_input,
            game_state=game_state,
            force_cloud=self.force_cloud
        )
        
        # 显示回复
        if response.success:
            print(f"\n{response.text}\n")
            print(f"[系统] 模型: {response.model_used} | "
                  f"耗时: {response.latency:.2f}s | "
                  f"记忆: {response.memory_used}条")
        else:
            print(f"\n[错误] {response.error}\n")
    
    def run(self) -> None:
        """运行主循环"""
        # 初始化
        if not self.initialize():
            print("\n初始化失败，请检查配置后重试。")
            return
        
        # 创建Agent
        if not self.create_agent():
            print("\n创建Agent失败，请检查角色配置。")
            return
        
        # 打印欢迎信息
        print("\n" + "=" * 60)
        print(f"开始与 {self.agent.character_name} 对话")
        print("输入 /help 查看可用命令，/exit 退出")
        print("=" * 60 + "\n")
        
        # 主循环
        self.running = True
        while self.running:
            try:
                # 获取用户输入
                user_input = input("你: ").strip()
                
                if not user_input:
                    continue
                
                # 检查是否是命令
                if user_input.startswith("/"):
                    self.running = self.handle_command(user_input)
                else:
                    # 处理正常输入
                    self.process_input(user_input)
                
            except KeyboardInterrupt:
                print("\n\n再见！")
                break
            except Exception as e:
                print(f"\n[错误] {e}\n")


def main():
    """主函数"""
    demo = NPCDemo()
    demo.run()


if __name__ == "__main__":
    main()
