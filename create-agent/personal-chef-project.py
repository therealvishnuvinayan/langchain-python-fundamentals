from typing import Any

import dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from tavily import TavilyClient
from rich import print

dotenv.load_dotenv()

tavily_client = TavilyClient()


@tool
def web_search(query: str) -> dict[str, Any]:
    """
    Perform a web search using Tavily's API.

    Args:
        query (str): The search query.

    Returns:
        dict: The search results.
    """
    try:
        results = tavily_client.search(query)
        return results
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


system_prompt = """
You are a personal chef assistant. You can help users with meal planning, recipe suggestions, and cooking tips. You can also perform web searches to find recipes or cooking techniques. Use the web_search tool when necessary to provide accurate and up-to-date information. Always provide clear and concise responses, and ensure that your suggestions are practical and easy to follow. If you cannot find a recipe or information, you should inform the user and suggest alternative options or similar recipes."""

agent = create_agent(
    model="openai:gpt-5.4-mini",
    tools=[web_search],
    system_prompt=system_prompt,
    checkpointer=InMemorySaver()
)

config = { 'configurable': { 'thread_id': '1'}}

while True:
    user_input = input("\nYou:")

    if user_input.lower() == "q":
            break
    question = HumanMessage(content=user_input)
        
    response = agent.invoke({"messages": [question]}, config=config)

    print(response["messages"][-1].content)

