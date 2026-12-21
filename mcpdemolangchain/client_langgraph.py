import asyncio
import sys
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

load_dotenv()

MATH_SERVER = Path(__file__).parent / "mathserver.py"


class State(TypedDict):
    messages: Annotated[list, add_messages]


def build_graph(tools):
    model = init_chat_model("gpt-5.4", model_provider="openai").bind_tools(tools)

    async def call_model(state: State):
        return {"messages": [await model.ainvoke(state["messages"])]}

    builder = StateGraph(State)
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "model")
    # Goes to "tools" if the model asked for a tool, otherwise to END
    builder.add_conditional_edges("model", tools_condition)
    # Send tool results back to the model
    builder.add_edge("tools", "model")
    return builder.compile()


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

    graph = build_graph(await client.get_tools())

    for question in ["What is (3 + 5) x 12?", "What is the weather in Chennai?"]:
        print(f"\n=== {question}")
        # stream_mode="updates" yields each node's output as it finishes
        async for update in graph.astream(
            {"messages": [{"role": "user", "content": question}]},
            stream_mode="updates",
        ):
            for node, output in update.items():
                for message in output["messages"]:
                    calls = getattr(message, "tool_calls", [])
                    if calls:
                        text = ", ".join(f"{c['name']}({c['args']})" for c in calls)
                    else:
                        text = message.text
                    print(f"[{node}] {text}")


if __name__ == "__main__":
    asyncio.run(main())
