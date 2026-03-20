import asyncio
import json
import os
from typing import List, Dict, Any, Optional
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.sse import sse_client
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI


# 初始化大模型客户端
llm = ChatOpenAI(
    model="deepseek-ai/DeepSeek-V3.2",   # 模型名称
    temperature=0.7,
    api_key="****",  # 替换为你的api-key
    base_url="****",   # 替换为你的模型访问地址
) 

# MCP服务器配置类
class MCPConfig:
    """MCP服务器配置"""
    def __init__(self, name: str, server_type: str = "stdio", **kwargs):
        """
        :param name: 服务器名称（唯一标识）
        :param server_type: 服务器类型，'stdio' 或 'sse'
        :param kwargs: 连接参数
        """
        self.name = name
        self.server_type = server_type
        self.params = kwargs
    
    def __repr__(self):
        return f"MCPConfig(name={self.name}, type={self.server_type})"

# 多服务器配置, 替换为你自己需要的mcp-server
MCP_SERVERS = [
    # 数学计算服务器 (stdio)
    MCPConfig(
        name="math_server",
        server_type="stdio",
        command="python",
        args=["./math_server.py"]
    ),
    
    # 时间服务器服务器 (SSE) 
    MCPConfig(
        name="time_server",
        server_type="sse",
        url="http://localhost:8030/sse"
    ),
    
    # 事件存储服务器服务器 (SSE) 
    MCPConfig(
        name="memo_pad_server",
        server_type="sse",
        url="http://localhost:8020/sse"
    ),
]

class MultiMCPServerManager:
    """
    多MCP服务器管理器
    负责同时管理多个MCP服务器的连接和工具
    """
    
    def __init__(self, server_configs: List[MCPConfig]):
        """
        初始化服务器管理器
        
        Args:
            server_configs: MCP服务器配置列表
        """
        self.server_configs = server_configs
        self.sessions: Dict[str, ClientSession] = {}
        self.clients: Dict[str, Any] = {}
        self.tools: List[Any] = []
        self.exit_stack = AsyncExitStack()
    
    async def connect_all(self):
        """
        连接到所有配置的MCP服务器
        """
        print(f"\n正在连接到 {len(self.server_configs)} 个MCP服务器...")
        
        for config in self.server_configs:
            try:
                print(f"  正在连接 {config.name} ({config.server_type})...", end="", flush=True)
                
                if config.server_type == "stdio":
                    # 创建stdio服务器参数
                    server_params = StdioServerParameters(
                        command=config.params.get("command"),
                        args=config.params.get("args", [])
                    )
                    
                    # 使用stdio客户端连接
                    client = await self.exit_stack.enter_async_context(
                        stdio_client(server_params)
                    )
                    read, write = client
                    
                elif config.server_type == "sse":
                    # 使用SSE客户端连接
                    url = config.params.get("url")
                    headers = config.params.get("headers", {})
                    
                    client = await self.exit_stack.enter_async_context(
                        sse_client(url, headers=headers)
                    )
                    read, write = client
                    
                else:
                    print(f"  ❌ 不支持的服务器类型: {config.server_type}")
                    continue
                
                # 创建会话
                session = await self.exit_stack.enter_async_context(
                    ClientSession(read, write)
                )
                await session.initialize()
                
                # 保存会话和客户端
                self.sessions[config.name] = session
                self.clients[config.name] = client
                
                # 加载此服务器的工具
                server_tools = await load_mcp_tools(session)
                
                # 为工具添加服务器名称前缀，避免名称冲突
                for tool in server_tools:
                    original_name = tool.name
                    tool.name = f"{config.name}_{original_name}"
                    tool.description = f"[来自{config.name}服务器] {tool.description}"
                
                self.tools.extend(server_tools)
                
                print(f" ✅ 加载了 {len(server_tools)} 个工具")
                
            except Exception as e:
                print(f" ❌ 连接失败: {e}")
        
        print(f"\n总计加载了 {len(self.tools)} 个工具")
        return self.tools
    
    async def disconnect_all(self):
        """
        断开所有服务器连接
        """
        print("\n正在断开所有服务器连接...")
        await self.exit_stack.aclose()
        self.sessions.clear()
        self.clients.clear()
        self.tools.clear()
        print("所有连接已关闭")
    
    def list_servers(self):
        """列出所有已连接的服务器"""
        return list(self.sessions.keys())
    
    def get_server_stats(self):
        """获取服务器统计信息"""
        stats = {}
        for name, session in self.sessions.items():
            stats[name] = {
                "tools": [t.name for t in self.tools if t.name.startswith(f"{name}_")],
                "type": next((c.server_type for c in self.server_configs if c.name == name), "unknown")
            }
        return stats

# 流式输出处理函数
async def process_streaming_response(stream):
    """处理流式响应并实时输出结果"""
    steps = []
    final_answer_parts = []
    
    print("\n" + "="*50)
    print("开始处理您的问题...")
    print("="*50)
    
    async for chunk in stream:
        if isinstance(chunk, dict):
            if "messages" in chunk:
                for message in chunk["messages"]:
                    # 处理工具调用
                    if hasattr(message, "additional_kwargs") and "tool_calls" in message.additional_kwargs:
                        tool_calls = message.additional_kwargs["tool_calls"]
                        for tool_call in tool_calls:
                            tool_name = tool_call["function"]["name"]
                            try:
                                args_str = tool_call["function"]["arguments"]
                                if isinstance(args_str, str):
                                    args_dict = json.loads(args_str)
                                    args_formatted = ", ".join([f"{k}={v}" for k, v in args_dict.items()])
                                else:
                                    args_formatted = str(args_str)
                                step_info = f"调用工具: {tool_name}({args_formatted})"
                                if step_info not in steps:
                                    steps.append(step_info)
                                    
                                    # 提取服务器信息
                                    server_name = tool_name.split('_')[0] if '_' in tool_name else "未知"
                                    print(f"\n🔧 [{server_name}] 调用: {tool_name}({args_formatted})")
                            except:
                                step_info = f"调用工具: {tool_name}"
                                if step_info not in steps:
                                    steps.append(step_info)
                                    print(f"\n🔧 调用: {tool_name}")
                    
                    # 处理工具结果
                    elif hasattr(message, "type") and message.type == "tool":
                        tool_name = getattr(message, "name", "未知工具")
                        tool_result = message.content
                        step_info = f"{tool_name} 的结果"
                        if step_info not in steps:
                            steps.append(step_info)
                            
                            # 提取服务器信息
                            server_name = tool_name.split('_')[0] if '_' in tool_name else "未知"
                            result_preview = str(tool_result)[:100] + "..." if len(str(tool_result)) > 100 else str(tool_result)
                            print(f"\n📊 [{server_name}] 结果: {result_preview}")
                    
                    # 处理AI响应
                    elif hasattr(message, "type") and message.type == "ai" and message.content:
                        if message.content not in final_answer_parts:
                            final_answer_parts.append(message.content)
                            print(f"\n💭 AI: {message.content}", end="", flush=True)
            
            elif "agent" in chunk and "messages" in chunk["agent"]:
                messages = chunk["agent"]["messages"]
                for msg in messages:
                    if hasattr(msg, "content") and msg.content:
                        if msg.content not in final_answer_parts:
                            final_answer_parts.append(msg.content)
                            print(msg.content, end="", flush=True)
        
        elif hasattr(chunk, "content") and chunk.content:
            print(chunk.content, end="", flush=True)
        
        elif isinstance(chunk, str):
            print(chunk, end="", flush=True)
    
    print("\n" + "="*50)
    print("处理完成！")
    print("="*50)
    
    return {
        "steps": steps,
        "final_answer": "".join(final_answer_parts)
    }

async def run_multi_server_agent(server_configs: List[MCPConfig] = None):
    """
    运行多服务器代理
    
    Args:
        server_configs: 服务器配置列表，如果为None则使用默认配置
    """
    if server_configs is None:
        server_configs = MCP_SERVERS
    
    if not server_configs:
        print("错误：没有配置任何MCP服务器")
        return
    
    # 创建服务器管理器
    manager = MultiMCPServerManager(server_configs)
    
    try:
        # 连接所有服务器
        tools = await manager.connect_all()
        
        if not tools:
            print("错误：没有加载到任何工具")
            return
        
        # 显示服务器统计信息
        stats = manager.get_server_stats()
        print("\n📡 已连接的服务器:")
        for server_name, info in stats.items():
            print(f"  • {server_name} ({info['type']}): {len(info['tools'])} 个工具")
        
        # 创建代理
        agent = create_react_agent(llm, tools)
        
        # 循环接收用户输入
        while True:
            try:
                user_input = input("\n💬 请输入您的问题（或输入 'exit' 退出）：")
                if user_input.lower() in ["exit", "quit", "q"]:
                    break
                
                if not user_input.strip():
                    print("请输入有效的问题")
                    continue
                
                print("\n正在处理您的问题，多个服务器协同工作...")
                
                # 使用流式方式处理问题
                stream = agent.astream(
                    {"messages": [{"role": "user", "content": user_input}]},
                    stream_mode="values"
                )
                
                # 处理流式响应
                result = await process_streaming_response(stream)
                
                # 显示步骤统计
                if result["steps"]:
                    print(f"\n\n📝 执行了 {len(result['steps'])} 个步骤")
                    
            except KeyboardInterrupt:
                print("\n\n程序被用户中断")
                break
            except Exception as e:
                print(f"处理问题时发生错误：{e}")
                continue
                
    except Exception as e:
        print(f"运行代理时发生错误：{e}")
    finally:
        # 断开所有连接
        await manager.disconnect_all()

# 带工具选择的高级版本
async def run_multi_server_agent_with_selection():
    """
    支持选择特定服务器的工具
    """
    # 可以选择启用哪些服务器
    enabled_servers = []
    
    print("\n可用的MCP服务器：")
    for i, config in enumerate(MCP_SERVERS, 1):
        print(f"  {i}. {config.name} ({config.server_type})")
    
    while True:
        choice = input("\n请选择要启用的服务器编号（多个用逗号分隔，直接回车启用全部）：").strip()
        
        if not choice:
            enabled_servers = MCP_SERVERS
            break
        
        try:
            indices = [int(x.strip()) - 1 for x in choice.split(',')]
            enabled_servers = [MCP_SERVERS[i] for i in indices if 0 <= i < len(MCP_SERVERS)]
            if enabled_servers:
                break
            else:
                print("无效选择，请重试")
        except:
            print("输入格式错误，请用逗号分隔数字")
    
    await run_multi_server_agent(enabled_servers)

# 动态添加服务器的高级版本
async def main_advanced():
    """高级主函数，支持动态添加服务器"""
    servers = MCP_SERVERS.copy()
    
    print("="*50)
    print("多MCP服务器代理客户端")
    print("="*50)
    
    while True:
        print("\n选项：")
        print("  1. 使用当前配置的服务器")
        print("  2. 选择特定服务器")
        print("  3. 添加新服务器")
        print("  4. 查看当前服务器列表")
        print("  5. 退出")
        
        choice = input("\n请选择：").strip()
        
        if choice == "1":
            await run_multi_server_agent(servers)
        
        elif choice == "2":
            await run_multi_server_agent_with_selection()
        
        elif choice == "3":
            # 添加新服务器
            print("\n添加新服务器：")
            name = input("请输入服务器名称（唯一标识）：").strip()
            print("服务器类型：")
            print("  1. stdio (本地进程)")
            print("  2. sse (远程服务器)")
            
            type_choice = input("请选择类型：").strip()
            
            if type_choice == "1":
                command = input("请输入命令 (如 python)：").strip()
                script = input("请输入脚本路径：").strip()
                
                new_server = MCPConfig(
                    name=name,
                    server_type="stdio",
                    command=command,
                    args=[script]
                )
                servers.append(new_server)
                print(f"服务器 '{name}' 添加成功！")
            
            elif type_choice == "2":
                url = input("请输入SSE URL：").strip()
                headers_input = input("是否需要认证头？(y/n): ").strip().lower()
                headers = {}
                if headers_input == 'y':
                    token = input("请输入Bearer Token：").strip()
                    headers = {"Authorization": f"Bearer {token}"}
                
                new_server = MCPConfig(
                    name=name,
                    server_type="sse",
                    url=url,
                    headers=headers
                )
                servers.append(new_server)
                print(f"服务器 '{name}' 添加成功！")
        
        elif choice == "4":
            print(f"\n当前服务器列表 ({len(servers)} 个):")
            for i, server in enumerate(servers, 1):
                if server.server_type == "stdio":
                    details = f"{server.params.get('command')} {server.params.get('args', [''])[0]}"
                else:
                    details = server.params.get('url', '')
                print(f"  {i}. {server.name} ({server.server_type}) - {details}")
        
        elif choice == "5":
            break

if __name__ == "__main__":
    try:
        # 基础版本：自动连接所有配置的服务器
        asyncio.run(run_multi_server_agent())
        
        # 高级版本（取消注释使用）
        # asyncio.run(main_advanced())
        
    except KeyboardInterrupt:
        print("\n程序已退出")
    except Exception as e:
        print(f"程序运行出错：{e}")