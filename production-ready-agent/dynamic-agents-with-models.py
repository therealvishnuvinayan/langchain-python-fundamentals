from typing import Callable

import dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from rich import print

dotenv.load_dotenv()

large_model = init_chat_model("openai:gpt-5.4")
standard_model = init_chat_model("openai:gpt-5.4-mini")


@wrap_model_call
def state_based_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Select a model based on conversation length."""

    message_count = len(request.messages)

    if message_count > 10:
        model = large_model
        print("[bold magenta]Using GPT-5.4[/bold magenta]")
    else:
        model = standard_model
        print("[bold cyan]Using GPT-5.4 Mini[/bold cyan]")

    print(f"[yellow]Message count: {message_count}[/yellow]")

    request = request.override(model=model)

    return handler(request)


agent = create_agent(
    model=standard_model,
    middleware=[state_based_model],
    checkpointer=InMemorySaver(),
    system_prompt="You are roleplaying a helpful office intern.",
)

config = {"configurable": {"thread_id": "1"}}

while True:
    user_input = input("\nYou: ").strip()

    if user_input.lower() == "q":
        break

    response = agent.invoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=config,
    )

    print("[bold green]AI:[/bold green]", response["messages"][-1].content)