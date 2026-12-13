import dotenv
from rich import print
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

dotenv.load_dotenv()

agent = create_agent(
    model="openai:gpt-5.4-mini",
    checkpointer=InMemorySaver(),
)

# question = HumanMessage(
#     content="hello, my name is Vishnu. and my favourite color is green",
# )

config = {"configurable": {"thread_id": "1"}}

while True:
    user_input = input("\nYou:")

    if user_input.lower() == "q":
            break
    question = HumanMessage(content=user_input)
        
    response = agent.invoke({"messages": [question]}, config=config)

    print(response)
    
# print(response["messages"][-1].content)  # Output: Hello Vishnu! It's nice to meet you. Green is a great color!

