import dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from rich import print

dotenv.load_dotenv()

agent = create_agent(
    model="openai:gpt-5.4-mini",
    checkpointer=InMemorySaver(),
    middleware=[
        SummarizationMiddleware(
            model="openai:gpt-5.4-mini",
            trigger=("tokens", 100),
            keep=("messages", 1),
        )
    ],
)

config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {
        "messages": [
            HumanMessage(content="What is the capital of the moon?"),
            AIMessage(content="The capital of the moon is Lunapolis."),
            HumanMessage(content="What is the weather in Lunapolis?"),
            AIMessage(
                content="Skies are clear, with a high of 120C and a low of -100C."
            ),
            HumanMessage(content="How many cheese miners live in Lunapolis?"),
            AIMessage(content="There are 100,000 cheese miners living in Lunapolis."),
            HumanMessage(content="Do you think the cheese miners' union will strike?"),
            AIMessage(content="Yes, because they are unhappy with the new president."),
            HumanMessage(
                content="If you were Lunapolis' new president, how would you respond to the cheese miners' union?"
            ),
        ]
    },
    config=config,
)

print("[bold cyan]Conversation after summarization:[/bold cyan]")

for message in response["messages"]:
    message.pretty_print()

print("\n[bold green]Final AI Response:[/bold green]")
print(response["messages"][-1].content)
