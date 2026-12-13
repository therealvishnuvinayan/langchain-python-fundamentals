from typing import Any

import dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_agent
from langchain.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from rich import print

dotenv.load_dotenv()


@before_agent
def trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Remove all tool messages from the state."""

    messages = state["messages"]

    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]

    if not tool_messages:
        return None

    return {"messages": [RemoveMessage(id=m.id) for m in tool_messages]}


agent = create_agent(
    model="openai:gpt-5.4-mini",
    checkpointer=InMemorySaver(),
    middleware=[trim_messages],
)

config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {
        "messages": [
            HumanMessage(content="My device won't turn on. What should I do?"),
            ToolMessage(
                content="blorp-x7 initiating diagnostic ping...",
                tool_call_id="1",
            ),
            AIMessage(content="Is the device plugged in and turned on?"),
            HumanMessage(content="Yes, it's plugged in and turned on."),
            ToolMessage(
                content="temp=42C voltage=2.9v … greeble complete.",
                tool_call_id="2",
            ),
            AIMessage(content="Is the device showing any lights or indicators?"),
            HumanMessage(content="Yes, it has a red light on."),
        ]
    },
    config=config,
)

print("[bold cyan]Conversation after trimming:[/bold cyan]")

for message in response["messages"]:
    message.pretty_print()

print("\n[bold green]Final AI Response:[/bold green]")
print(response["messages"][-1].content)
