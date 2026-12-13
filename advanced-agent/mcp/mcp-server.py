from typing import Any

import dotenv
from mcp.server.fastmcp import FastMCP
from requests import get
from tavily import TavilyClient

dotenv.load_dotenv()

mcp = FastMCP("mcp_server")

tavily_client = TavilyClient()


# Tool
@mcp.tool()
def web_search(query: str) -> dict[str, Any]:
    """Perform a web search using Tavily's API."""
    return tavily_client.search(query)


# Resource
@mcp.resource(
    "github://langchain-ai/langchain-mcp-adapters/blob/main/README.md"
)
def github_file() -> str:
    """Fetch the README file from the LangChain MCP adapters repository."""

    url = (
        "https://raw.githubusercontent.com/"
        "langchain-ai/langchain-mcp-adapters/main/README.md"
    )

    response = get(url, timeout=30)
    response.raise_for_status()

    return response.text


# Prompt template
@mcp.prompt()
def prompt() -> str:
    """Provide instructions for the LangChain assistant."""

    return """
You are a helpful assistant that answers user questions about
LangChain, LangGraph and LangSmith.

You have access to the following:

- web_search: Perform web searches using Tavily's API.
- GitHub README: Repository documentation provided as context.

Use the available documentation to answer questions.

If additional or current information is required, use the
web_search tool.

You may search multiple times to find the best answer.

If you cannot find an answer, inform the user clearly.

Do not invent information.
"""


if __name__ == "__main__":
    mcp.run(transport="stdio")