import os

import dotenv
from rich import print
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.messages import HumanMessage

dotenv.load_dotenv()


@tool("square_root", description="Calculate the square root of a number.")
def square_root(number: float) -> float:
    """Calculate the square root of a number."""
    print(f"Calculating the square root of {number}...")
    return number**0.5


# result = square_root.invoke({"number": 16})  # Output: 4.0

agent = create_agent(
    model="openai:gpt-5.4-mini",
    system_prompt="You are a helpful assistant that can calculate the square root of a number.",
    tools=[square_root],
)

question = HumanMessage(content="What is the square root of 17?")

response = agent.invoke({"messages": [question]})

print(response["messages"][-1].content)  # Output: 4.0
print(response["messages"])
