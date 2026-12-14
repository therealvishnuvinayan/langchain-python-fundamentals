from dataclasses import dataclass
from typing import Any, Callable

import dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_community.utilities import SQLDatabase
from tavily import TavilyClient

dotenv.load_dotenv()

tavily_client = TavilyClient()

db = SQLDatabase.from_uri("sqlite:///resources/Chinook.db")


@tool
def web_search(query: str) -> dict[str, Any]:
    """Search the web for information."""
    return tavily_client.search(query)


@tool
def sql_query(query: str) -> str:
    """Obtain information from the database using SQL queries."""
    try:
        return db.run(query)
    except Exception as e:
        return f"Error: {e}"


@dataclass
class UserRole:
    user_role: str = "external"


@wrap_model_call
def dynamic_tool_call(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Dynamically select tools based on the runtime context."""

    user_role = request.runtime.context.user_role

    if user_role != "internal":
        request = request.override(tools=[web_search])

    return handler(request)


agent = create_agent(
    model="openai:gpt-5.4-mini",
    tools=[web_search, sql_query],
    middleware=[dynamic_tool_call],
    context_schema=UserRole,
)

response = agent.invoke(
    {
        "messages": [
            HumanMessage(
                content="How many artists are in the database?"
            )
        ]
    },
    context=UserRole(user_role="internal"),
)

print(response["messages"][-1].content)