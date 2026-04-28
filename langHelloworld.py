from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import BaseTool, tool
from typing import List, Any, Optional
import langchain

print(f"LangChain版本: {langchain.__version__}")


# 创建自定义工具
@tool
def search_web(query: str) -> str:
    """使用DuckDuckGo搜索互联网信息"""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = []
            for r in ddgs.text(query, max_results=3):
                results.append(f"标题: {r['title']}\n摘要: {r['body']}\n链接: {r['href']}\n")
            return "\n".join(results) if results else "未找到相关信息"
    except ImportError:
        return "需要安装duckduckgo-search包：pip install duckduckgo-search"
    except Exception as e:
        return f"搜索时出错: {str(e)}"

@tool
def searxng_search(query: str) -> str:
    """调用本地 SearXNG 私有搜索"""
    url = "http://127.0.0.1:8888/search"
    params = {
        "q": query,
        "format": "json",
        "engines": "bing,baidu",  # 只调用快的引擎
        "timeout": 10
    }
    try:
        import requests
        resp = requests.get(url, params=params)
        results = resp.json()
        # 格式化结果返回给大模型
        return "\n".join([
            f"标题：{r['title']}\n链接：{r['url']}\n内容：{r['content'][:200]}..."
            for r in results.get("results", [])[:3]  # 只返回前3条结果，提速
        ])
    except Exception as e:
        return f"搜索失败：{str(e)}"

@tool
def calculator(expression: str) -> str:
    """执行数学计算，支持基本运算如：3 + 5 * 2"""
    try:
        # 安全地评估数学表达式
        import ast
        import operator as op

        # 允许的操作符
        allowed_operators = {
            ast.Add: op.add,
            ast.Sub: op.sub,
            ast.Mult: op.mul,
            ast.Div: op.truediv,
            ast.Pow: op.pow,
            ast.BitXor: op.xor,
            ast.USub: op.neg
        }

        def eval_expr(expr):
            return eval_(ast.parse(expr, mode='eval').body)

        def eval_(node):
            if isinstance(node, ast.Num):  # <3.8
                return node.n
            elif isinstance(node, ast.Constant):  # >=3.8
                return node.value
            elif isinstance(node, ast.BinOp):
                return allowed_operators[type(node.op)](eval_(node.left), eval_(node.right))
            elif isinstance(node, ast.UnaryOp):
                return allowed_operators[type(node.op)](eval_(node.operand))
            else:
                raise TypeError(node)

        result = eval_expr(expression)
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算错误: {str(e)}，请确保输入有效的数学表达式"


@tool
def get_current_time() -> str:
    """获取当前日期和时间"""
    from datetime import datetime
    now = datetime.now()
    return now.strftime("%Y年%m月%d日 %H:%M:%S")


def load_local_llm():
    """加载本地LLM模型"""
    try:
        # 方法1: 使用Ollama（需要先安装并运行Ollama）
        from langchain_ollama import OllamaLLM,ChatOllama
        # llm = OllamaLLM(model="llama2", temperature=0.1)
        # llm = OllamaLLM(model="deepseek-v2", temperature=0.1)
        llm = ChatOllama(
            model="qwen2.5:7b-instruct",  # 或者您本地的其他模型
            temperature=0.1,
            num_predict=2048
        )
        print("使用Ollama deepseek-v2模型")
        return llm
    except ImportError:
        print("Ollama不可用，尝试其他方法...")

    try:
        # 方法2: 使用Transformers（需要安装transformers和torch）
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        from langchain_community.llms import HuggingFacePipeline

        model_name = "gpt2"  # 可以使用其他小型模型，如"distilgpt2"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)

        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_length=100,
            temperature=0.1
        )

        llm = HuggingFacePipeline(pipeline=pipe)
        print(f"使用HuggingFace模型: {model_name}")
        return llm
    except Exception as e:
        print(f"HuggingFace不可用: {e}")

    # 方法3: 使用模拟LLM（用于测试）
    from langchain.llms.fake import FakeListLLM
    responses = [
        "我可以帮您搜索信息。",
        "这是搜索结果：...",
        "当前时间是2024年1月1日 12:00:00"
    ]
    llm = FakeListLLM(responses=responses)
    print("使用模拟LLM（仅用于测试）")
    return llm


def main():
    """主函数：创建和使用智能体"""

    # 1. 加载LLM
    print("正在加载LLM...")
    llm = load_local_llm()

    # 2. 准备工具
    print("正在准备工具...")
    tools = [search_web, calculator, get_current_time]

    # 3. 创建智能体
    print("正在创建智能体...")

    # 自定义系统提示词
    system_prompt = """你是一个多功能的AI助手，具有以下能力：
    1. 搜索互联网最新信息
    2. 执行数学计算
    3. 提供当前时间

    请根据用户的需求选择适当的工具。
    如果用户的问题需要多个步骤，请逐步思考并执行。
    保持回答准确、简洁、有帮助。"""

    # 创建智能体
    agent = create_intelligent_agent(
        llm=llm,
        tools=tools,
        system_prompt=system_prompt
    )

    print("智能体创建成功！")

    # 4. 测试智能体
    test_queries = [
        "今天是几月几号？现在几点？",
        "计算一下(15 + 27) * 3 等于多少",
        "搜索一下今天的热门新闻"
    ]

    print("\n=== 开始测试 ===")
    for i, query in enumerate(test_queries, 1):
        print(f"\n测试 {i}: {query}")
        print("-" * 50)
        try:
            response = agent.invoke({"input": query})
            print(f"智能体回答: {response['output']}")
        except Exception as e:
            print(f"执行出错: {str(e)}")
        print("-" * 50)

    # 5. 交互模式
    print("\n=== 进入交互模式 ===")
    print("输入 '退出' 或 'quit' 结束对话")

    while True:
        user_input = input("\n您: ")
        if user_input.lower() in ['退出', 'quit', 'exit']:
            print("再见！")
            break

        try:
            response = agent.invoke({"input": user_input})
            print(f"助手: {response['output']}")
        except Exception as e:
            print(f"出错了: {str(e)}")


if __name__ == "__main__":
    # 检查依赖
    print("检查依赖包...")
    required_packages = ['langchain', 'langchain-core', 'langchain-community']

    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✓ {package} 已安装")
        except ImportError:
            print(f"✗ {package} 未安装")
            print(f"  请运行: pip install {package}")

    main()