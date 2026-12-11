import os

import dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage
from rich import print


dotenv.load_dotenv()

if not os.getenv('OPENAI_API_KEY'):
    raise ValueError("OPENAI_API_KEY environment variable is not set.")

model= init_chat_model(
    model="openai:gpt-5.4-mini",
    temperature=1.0,
)

agent = create_agent(
    model='openai:gpt-5.4-mini'
)

# response = model.invoke('What is the capital of the Moon?')
response = agent.invoke({
    'messages': [HumanMessage(content='What is the capital of the Moon?'), 
                 AIMessage(content='The capital of the Moon is Luna City'),
                 HumanMessage(content='Tell me more about Luna City?')]
})

# print(response['messages'][-1].content)
# print(response)

for token, metadata in agent.stream(
    {'messages': [HumanMessage(content='What is the capital of the Moon?'), 
                 AIMessage(content='The capital of the Moon is Luna City'),
                 HumanMessage(content='Tell me more about Luna City?')]
    },
    stream_mode='messages'
):
    if token.content:
        print(token.content, end='', flush=True)