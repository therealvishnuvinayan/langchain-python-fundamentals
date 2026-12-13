import os

import dotenv
from rich import print
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.messages import HumanMessage

from typing import Any
from tavily import TavilyClient


dotenv.load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY environment variable is not set.")

if not os.getenv("TAVILY_API_KEY"):
    raise ValueError("TAVILY_API_KEY environment variable is not set.")

tavily_client = TavilyClient(
    api_key=os.environ.get("TAVILY_API_KEY"),
)


@tool(
    "get_current_weather", description="Get the current weather for a given location."
)
def get_current_weather(location: str) -> dict[str, Any]:
    """Get the current weather for a given location."""
    print(f"Getting current weather for {location}...")
    return tavily_client.search(
        query=f"Current weather in {location}", include_answers=True, max_results=3
    )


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

weather_agent = create_agent(
    model="openai:gpt-5.4-mini",
    system_prompt="You are a helpful assistant that can get the current weather for a given location.",
    tools=[get_current_weather],
)

weather_question = HumanMessage(content="What is the current weather in San Francisco?")

response = weather_agent.invoke({"messages": [weather_question]})

print(
    response["messages"][-1].content
)  # Output: The current weather in San Francisco is 68°F and sunny.

# question = HumanMessage(content="What is the square root of 17?")

# response = agent.invoke({"messages": [question]})

# print(response["messages"][-1].content)  # Output: 4.0
# print(response["messages"])

# no_tool_agent = create_agent(
#     model="openai:gpt-5.4-mini",
# )

# question = HumanMessage(content='what is the current weather in san francisco?')
# response = no_tool_agent.invoke({"messages": [question]})
# print(response["messages"][-1].content)  # Output: The current mayor of San Francisco is London Breed.
