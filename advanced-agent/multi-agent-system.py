import dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from rich import print

dotenv.load_dotenv()


@tool
def square_root(number: float) -> float:
    """Calculate the square root of a number."""
    return number**0.5


@tool
def square(number: float) -> float:
    """Calculate the square of a number."""
    return number**2


subagent_1 = create_agent(
    model="openai:gpt-5.4-mini",
    tools=[square_root],
    system_prompt="Use the square_root tool to calculate square roots.",
)

subagent_2 = create_agent(
    model="openai:gpt-5.4-mini",
    tools=[square],
    system_prompt="Use the square tool to calculate squares.",
)


@tool
def call_subagent_1(number: float) -> str:
    """Call subagent 1 to calculate the square root of a number."""
    print("[bold cyan]Called Subagent 1[/bold cyan]")

    response = subagent_1.invoke(
        {
            "messages": [
                HumanMessage(
                    content=f"Calculate the square root of {number}"
                )
            ]
        }
    )

    return response["messages"][-1].text


@tool
def call_subagent_2(number: float) -> str:
    """Call subagent 2 to calculate the square of a number."""
    print("[bold cyan]Called Subagent 2[/bold cyan]")

    response = subagent_2.invoke(
        {
            "messages": [
                HumanMessage(
                    content=f"Calculate the square of {number}"
                )
            ]
        }
    )

    return response["messages"][-1].text


main_agent = create_agent(
    model="openai:gpt-5.4-mini",
    tools=[call_subagent_1, call_subagent_2],
    system_prompt="""
You are a helpful assistant who delegates mathematical calculations
to specialized subagents.

Use the appropriate subagent to calculate squares and square roots.
""",
)

question = "What is the square of 456?"

response = main_agent.invoke(
    {"messages": [HumanMessage(content=question)]}
)

print("[bold green]AI:[/bold green]", response["messages"][-1].text)