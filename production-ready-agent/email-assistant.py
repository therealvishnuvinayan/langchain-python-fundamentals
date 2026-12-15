from dataclasses import dataclass
from typing import Callable, NotRequired

import dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelRequest,
    ModelResponse,
    dynamic_prompt,
    wrap_model_call,
)
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from rich import print

dotenv.load_dotenv()


@dataclass
class EmailContext:
    email_address: str = "julie@example.com"
    password: str = "password123"


class AuthenticatedState(AgentState):
    authenticated: NotRequired[bool]


@tool
def check_inbox(runtime: ToolRuntime[EmailContext]) -> str:
    """Check the inbox for recent emails."""

    if not runtime.state.get("authenticated", False):
        return "Access denied. Authentication required."

    return """
    Hi Julie,

    I'm going to be in town next week and was wondering
    if we could grab a coffee?

    Best,
    Jane (jane@example.com)
    """


@tool
def send_email(
    to: str,
    subject: str,
    body: str,
    runtime: ToolRuntime[EmailContext],
) -> str:
    """Send a response email."""

    if not runtime.state.get("authenticated", False):
        return "Access denied. Authentication required."

    # Simulate sending an email
    return (
        f"Email sent to {to}\n"
        f"Subject: {subject}\n"
        f"Body: {body}"
    )


@tool
def authenticate(
    email: str,
    password: str,
    runtime: ToolRuntime[EmailContext],
) -> Command:
    """Authenticate the user with the given email and password."""

    authenticated = (
        email == runtime.context.email_address
        and password == runtime.context.password
    )

    message = (
        "Successfully authenticated"
        if authenticated
        else "Authentication failed"
    )

    return Command(
        update={
            "authenticated": authenticated,
            "messages": [
                ToolMessage(
                    content=message,
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


@wrap_model_call
def dynamic_tool_call(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Select available tools based on authentication status."""

    authenticated = request.state.get("authenticated", False)

    if authenticated:
        tools = [check_inbox, send_email]
    else:
        tools = [authenticate]

    return handler(request.override(tools=tools))


authenticated_prompt = """
You are a helpful email assistant.
You can check the inbox and send emails.

Use the available tools to perform email operations.
Do not claim an email was sent unless the tool succeeds.
If the user rejects sending an email, do not retry.
"""

unauthenticated_prompt = """
You are a helpful assistant that authenticates users.

Ask the user for their email address and password.
Use the authenticate tool to validate their credentials.

Do not attempt to access emails before authentication.
"""


@dynamic_prompt
def authentication_prompt(request: ModelRequest) -> str:
    """Generate a system prompt based on authentication status."""

    if request.state.get("authenticated", False):
        return authenticated_prompt

    return unauthenticated_prompt


agent = create_agent(
    model="openai:gpt-5.4-mini",
    tools=[authenticate, check_inbox, send_email],
    checkpointer=InMemorySaver(),
    state_schema=AuthenticatedState,
    context_schema=EmailContext,
    middleware=[
        dynamic_tool_call,
        authentication_prompt,
        HumanInTheLoopMiddleware(
            interrupt_on={
                "authenticate": False,
                "check_inbox": False,
                "send_email": {
                    "allowed_decisions": ["approve", "reject"]
                },
            }
        ),
    ],
)

config = {"configurable": {"thread_id": "1"}}

context = EmailContext()

while True:
    user_input = input("\nYou: ").strip()

    if user_input.lower() == "q":
        break

    if not user_input:
        continue

    response = agent.invoke(
        {"messages": [HumanMessage(content=user_input)]},
        context=context,
        config=config,
    )

    # Human-in-the-loop approval
    while response.get("__interrupt__"):
        interrupt = response["__interrupt__"][0]

        decisions = []

        for action in interrupt.value["action_requests"]:
            print("\n[bold yellow]Approval required[/bold yellow]")
            print(action["name"])
            print(action["args"])

            while True:
                approval = input("Approve? (y/n): ").strip().lower()

                if approval in {"y", "n"}:
                    break

            if approval == "y":
                decisions.append({"type": "approve"})
            else:
                decisions.append(
                    {
                        "type": "reject",
                        "message": "User rejected sending the email.",
                    }
                )

        response = agent.invoke(
            Command(resume={"decisions": decisions}),
            context=context,
            config=config,
        )

    print(
    "[bold green]AI:[/bold green]",
    response["messages"][-1].content,
    )

    print(f"[dim]Authenticated: {response.get('authenticated', False)}[/dim]")