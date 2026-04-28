import os
import math
import asyncio

# 核心：只使用 create_agent，不使用 AgentExecutor
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.chat_message_histories import ChatMessageHistory
from langHelloworld import load_local_llm,searxng_search
import gc



# ============================
# 1. 定义工具
# ============================
@tool
def get_weather(city: str) -> str:
    """获取指定城市的实时天气
    参数 city：城市名称
    """
    mock = {
        "北京": "晴，25℃，东风2级",
        "上海": "多云，28℃，南风3级",
        "广州": "小雨，30℃，东南风2级"
    }
    return mock.get(city, f"未查询到 {city} 天气")


@tool
def calculator(expression: str) -> str:
    """执行数学计算，支持 +-*/sqrt/pow
    参数 expression：数学表达式
    """
    try:
        allowed = {"sqrt": math.sqrt, "pow": math.pow, "abs": abs}
        result = eval(expression, {"__builtins__": None}, allowed)
        return f"计算结果：{result}"
    except Exception as e:
        return f"计算失败：{str(e)}"


tools = [get_weather, calculator]

# ============================
# 2. 大模型
# ============================
llm = load_local_llm()

# ============================
# 3. 标准 Prompt（必须包含 messages + agent_scratchpad）
# ============================
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是专业智能助手，必须严格调用工具回答，不编造信息。记住对话历史。"),
    MessagesPlaceholder(variable_name="messages"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# ============================
# 4. 核心：create_agent 创建 Agent（无 AgentExecutor）
# ============================
agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt="你是专业智能助手，必须严格调用工具回答，不编造信息。记住对话历史。"
        )

# ============================
# 5. 记忆管理
# ============================
memory = ChatMessageHistory()


# ============================
# 6. 异步调用：await agent.ainvoke（你要的写法 ✅）
# ============================
async def agent_chat(user_input: str):
    # 加入用户消息
    memory.add_message(HumanMessage(content=user_input))

    # ✅ 你要的调用方式：直接 agent.ainvoke，无 AgentExecutor
    response = await agent.ainvoke({
        "messages": memory.messages,
    })

    # 5. 输出结果
    final_message = response["messages"][-1].content
    # print(f"🤖 Agent: {final_message}")
    # 把回答加入记忆
    ai_msg = final_message
    memory.add_message(AIMessage(content=ai_msg))

    print("\n👤 用户：", user_input)
    print("🤖 助手：", ai_msg)
    return ai_msg


# ============================
# 演示入口
# ============================
async def main():
    print("🚀 基于 create_agent + 原生 ainvoke 的 Agent Demo\n")

    await agent_chat("北京天气怎么样？")
    await agent_chat("上海温度加上广州温度等于多少？")
    await agent_chat("我刚才问了哪几个城市？")


if __name__ == "__main__":
    asyncio.run(main())