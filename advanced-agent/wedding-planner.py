import asyncio
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any, NotRequired

import dotenv
from langchain.agents import AgentState, create_agent
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain_community.utilities import SQLDatabase
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from rich import print
from rich.markdown import Markdown
from tavily import TavilyClient

dotenv.load_dotenv()

MODEL = "openai:gpt-5.4-mini"

tavily_client = TavilyClient()


class WeddingState(AgentState):
    origin: NotRequired[str]
    destination: NotRequired[str]
    guest_count: NotRequired[int]
    genre: NotRequired[str]


# Database configuration
db_path = Path("resources/Chinook.db").resolve()

if not db_path.is_file():
    raise SystemExit(f"Database file not found at {db_path}")


def get_db_connection():
    return sqlite3.connect(
        f"{db_path.as_uri()}?mode=ro",
        uri=True,
    )


from sqlalchemy import create_engine

engine = create_engine(
    "sqlite://",
    creator=get_db_connection,
)

db = SQLDatabase(engine)


# =========================
# Specialist tools
# =========================


@tool
def web_search(query: str) -> dict[str, Any]:
    """Search the web for information."""
    print("[cyan]Searching the web...[/cyan]")

    return tavily_client.search(query)


@tool
def query_playlist_db(query: str) -> str:
    """Execute a read-only SQL query for playlist information."""

    print("[cyan]Querying playlist database...[/cyan]")

    try:
        return db.run(query)
    except Exception as e:
        return f"Error querying database: {e}"


@tool
def get_database_schema() -> str:
    """Get the database table names and schema."""

    return db.get_table_info()


async def main() -> None:

    # =========================
    # MCP client
    # =========================

    client = MultiServerMCPClient(
        {
            "travel_server": {
                "transport": "streamable_http",
                "url": "https://mcp.kiwi.com",
            }
        }
    )

    travel_tools = await client.get_tools()

    # =========================
    # Travel agent
    # =========================

    travel_agent = create_agent(
        model=MODEL,
        tools=travel_tools,
        system_prompt=f"""
You are a travel agent.

Today's date is {date.today().isoformat()}.

Search for flights to the desired wedding destination.

Consider:
- Lowest price
- Economy class
- Shortest duration
- Best season for a wedding at the destination

Search for one adult and a one-way ticket.

Do not ask follow-up questions.
Make reasonable assumptions and disclose them.
Use multiple searches if necessary.

Provide a shortlist with prices, dates, airlines,
duration and booking links where available.

Do not invent flight information or make bookings.
""",
    )

    # =========================
    # Venue agent
    # =========================

    venue_agent = create_agent(
        model=MODEL,
        tools=[web_search],
        system_prompt="""
You are a wedding venue specialist.

Search for venues in the desired destination.

Consider:
- Price
- Capacity suitable for the guest count
- Reviews
- Location
- Wedding facilities

Do not ask follow-up questions.

Use multiple searches if necessary.
Include sources and website links.

Clearly distinguish verified information from estimates.
Do not invent prices or availability.
""",
    )

    # =========================
    # Playlist agent
    # =========================

    playlist_agent = create_agent(
        model=MODEL,
        tools=[
            query_playlist_db,
            get_database_schema,
        ],
        system_prompt="""
You are a wedding playlist specialist.

Inspect the database schema before querying.

Curate a wedding playlist based on the requested genre.

Provide:
- Song name
- Artist
- Duration
- Individual price
- Total duration
- Total playlist cost

If a query fails, inspect the schema and correct the query.

Only execute read-only SQL queries.
Do not invent songs or prices.
""",
    )

    # =========================
    # Subagents as tools
    # =========================

    @tool
    async def search_flights(runtime: ToolRuntime) -> str:
        """Delegate flight searches to the travel specialist."""

        print("[bold cyan]Calling Travel Agent...[/bold cyan]")

        origin = runtime.state["origin"]
        destination = runtime.state["destination"]

        response = await travel_agent.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content=f"Find flights from {origin} to {destination}"
                    )
                ]
            }
        )

        return response["messages"][-1].text

    @tool
    async def search_venues(runtime: ToolRuntime) -> str:
        """Delegate venue searches to the venue specialist."""

        print("[bold magenta]Calling Venue Agent...[/bold magenta]")

        destination = runtime.state["destination"]
        capacity = runtime.state["guest_count"]

        query = (
            f"Find wedding venues in {destination} "
            f"for {capacity} guests."
        )

        response = await venue_agent.ainvoke(
            {"messages": [HumanMessage(content=query)]}
        )

        return response["messages"][-1].text

    @tool
    async def suggest_playlist(runtime: ToolRuntime) -> str:
        """Delegate playlist creation to the playlist specialist."""

        print("[bold yellow]Calling Playlist Agent...[/bold yellow]")

        genre = runtime.state["genre"]

        query = f"Create a {genre} wedding playlist."

        response = await playlist_agent.ainvoke(
            {"messages": [HumanMessage(content=query)]}
        )

        return response["messages"][-1].text

    # =========================
    # State management tool
    # =========================

    @tool
    def update_state(
        origin: str,
        destination: str,
        guest_count: int,
        genre: str,
        runtime: ToolRuntime,
    ) -> Command:
        """Update wedding state once all four required values are known."""

        print("[bold green]Updating Wedding State...[/bold green]")

        return Command(
            update={
                "origin": origin,
                "destination": destination,
                "guest_count": guest_count,
                "genre": genre,
                "messages": [
                    ToolMessage(
                        content="Successfully updated wedding state.",
                        tool_call_id=runtime.tool_call_id,
                    )
                ],
            }
        )

    # =========================
    # Coordinator agent
    # =========================

    coordinator = create_agent(
        model=MODEL,
        tools=[
            search_flights,
            search_venues,
            suggest_playlist,
            update_state,
        ],
        state_schema=WeddingState,
        checkpointer=InMemorySaver(),
        system_prompt="""
You are a professional wedding coordinator.

You manage three specialists:
- Travel agent
- Venue agent
- Playlist agent

First, collect the following information:
- Origin
- Destination
- Guest count
- Preferred music genre

If any information is missing, ask the user.

Once all four values are known:
1. Call update_state to save the information.
2. Delegate flight research to search_flights.
3. Delegate venue research to search_venues.
4. Delegate playlist creation to suggest_playlist.
5. Combine their responses into a complete wedding plan.

Never call the specialist tools before updating the state.

Do not invent information.
Do not make reservations or purchases.
""",
    )

    config = {"configurable": {"thread_id": "1"}}

    # =========================
    # Interactive conversation
    # =========================

    while True:
        user_input = input("\nYou: ").strip()

        if user_input.lower() == "q":
            break

        if not user_input:
            continue

        response = await coordinator.ainvoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ]
            },
            config=config,
        )

        print("\n[bold green]Wedding Coordinator:[/bold green]")

        print(Markdown(response["messages"][-1].text))

        # Inspect current custom state
        state = await coordinator.aget_state(config)

        print(
            "[bold cyan]Wedding State:[/bold cyan]",
            {
                key: value
                for key, value in state.values.items()
                if key != "messages"
            },
        )


if __name__ == "__main__":
    asyncio.run(main())