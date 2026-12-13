import asyncio
import sys
from datetime import date
from pathlib import Path

import dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from rich import print
from rich.markdown import Markdown

dotenv.load_dotenv()


async def main() -> None:
    server_path = Path(__file__).resolve().parent / "mcp-server.py"

    if not server_path.is_file():
        print(f"[bold red]MCP server not found:[/bold red] {server_path}")
        sys.exit(1)

    client = MultiServerMCPClient(
        {
            "local_server": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(server_path)],
            }
        }
    )

    # Get MCP tools
    tools = await client.get_tools()

    # Get MCP resources
    resources = await client.get_resources("local_server")

    # Get MCP prompts
    prompts = await client.get_prompt("local_server", "prompt")

    system_prompt = prompts[0].text

    # Convert resources into text
    resource_context = "\n\n".join(
        resource.as_string() for resource in resources
    )

    agent = create_agent(
        model="openai:gpt-5.4-mini",
        tools=tools,
        system_prompt=system_prompt,
    )

    question = HumanMessage(
        content=f"""
Question:
Tell me about the langchain-mcp-adapters library.

Repository documentation:
{resource_context}
"""
    )

    response = await agent.ainvoke(
        {"messages": [question]}
    )

    print("[bold green]AI Response:[/bold green]")
    print(Markdown(response["messages"][-1].text))


if __name__ == "__main__":
    asyncio.run(main())