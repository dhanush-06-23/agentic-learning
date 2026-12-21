import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

MATH_SERVER = Path(__file__).parent / "mathserver.py"


async def main():
    client = MultiServerMCPClient(
        {
            # stdio: the client starts this server itself
            "math": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(MATH_SERVER)],
            },
            # HTTP: start weather.py in another terminal first
            "weather": {
                "transport": "streamable_http",
                "url": "http://127.0.0.1:8000/mcp",
            },
        }
    )

    tools = await client.get_tools()
    print("Tools:", [tool.name for tool in tools])

    agent = create_agent(model="gpt-5.4", tools=tools)

    for question in ["What is (3 + 5) x 12?", "What is the weather in Chennai?"]:
        # MCP tools are async, so use ainvoke rather than invoke
        response = await agent.ainvoke(
            {"messages": [{"role": "user", "content": question}]}
        )
        print(f"\n=== {question}")
        for message in response["messages"]:
            for call in getattr(message, "tool_calls", []):
                print(f"Tool call: {call['name']}({call['args']})")
        print("Answer:", response["messages"][-1].text)


if __name__ == "__main__":
    asyncio.run(main())
