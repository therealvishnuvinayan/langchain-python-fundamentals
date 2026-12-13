from dataclasses import dataclass
from typing import NotRequired

import dotenv
from langchain.agents import AgentState, create_agent
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from rich import print

dotenv.load_dotenv()


@dataclass
class ColorContext:
    favorite_color: str = "green"
    least_favorite_color: str = "yellow"


class CustomState(AgentState):
    favorite_color: NotRequired[str]


@tool
def get_favorite_color(runtime: ToolRuntime[ColorContext]) -> str:
    """Get the favorite color of the user."""
    return runtime.state.get(
        "favorite_color", runtime.context.favorite_color
    )


@tool
def get_least_favorite_color(runtime: ToolRuntime[ColorContext]) -> str:
    """Get the least favorite color of the user."""
    return runtime.context.least_favorite_color


@tool
def update_favorite_color(
    favorite_color: str,
    runtime: ToolRuntime[ColorContext],
) -> Command:
    """Update the favorite color of the user once they have revealed it."""
    return Command(
        update={
            "favorite_color": favorite_color,
            "messages": [
                ToolMessage(
                    content=f"Successfully updated favorite color to {favorite_color}",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


agent = create_agent(
    model="openai:gpt-5.4-mini",
    context_schema=ColorContext,
    state_schema=CustomState,
    checkpointer=InMemorySaver(),
    tools=[
        get_favorite_color,
        get_least_favorite_color,
        update_favorite_color,
    ],
    system_prompt="""
        You are a helpful assistant.

        Use the available tools to retrieve the user's color preferences.
        When the user reveals or changes their favorite color,
        use the update_favorite_color tool.
    """,
)

config = {"configurable": {"thread_id": "2"}}

context = ColorContext()

while True:
    user_input = input("\nYou: ").strip()

    if user_input.lower() == "q":
        break

    question = HumanMessage(content=user_input)

    response = agent.invoke(
        {"messages": [question]},
        config=config,
        context=context,
    )

    print("[bold green]AI:[/bold green]", response["messages"][-1].content)