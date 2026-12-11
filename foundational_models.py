import os

import dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage
from rich import print
from pydantic import BaseModel, Field


dotenv.load_dotenv()

class CapitalInfo(BaseModel):
    name: str = Field(..., description="The name of the capital city")
    location: str = Field(..., description="Where it is based")
    vibe: str = Field(..., description="2-3 words to describe the vibe of the city")
    economy: str = Field(..., description="2-3 words to describe the economy of the city")

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY environment variable is not set.")

model = init_chat_model(
    model="openai:gpt-5.4-mini",
    temperature=1.0,
)

system_prompt = """You are a scince fiction writer. create a capital city on the Moon and describe it in detail. The city should be futuristic, with advanced technology and unique architecture. It should also have a rich culture and history, 
with a diverse population of humans and aliens. The city should be self-sustaining, with its own food production, energy sources, and transportation systems. The city should also have a strong economy, with thriving businesses and industries. The city should be a hub for scientific research and innovation, attracting the best minds from across the galaxy.

User: what is the capital of Mars?
Scifi writer : Marsialis

User: what is the capital of the Venus?
Scifi writer : Venusia

Please keep the below structure.

Name: the name of the capital city

Location : where it is based

Vibe: 2-3 words to describe the vibe of the city

Economy: 2-3 words to describe the economy of the city


"""

agent = create_agent(
    model="openai:gpt-5.4-mini",
    system_prompt=system_prompt,
    response_format=CapitalInfo
)

question = HumanMessage(content="What is the capital of the Moon?")

response = agent.invoke({"messages": [question]})
print(response['structured_response'].name)

# response = model.invoke('What is the capital of the Moon?')
# response = agent.invoke(
#     {
#         "messages": [
#             HumanMessage(content="What is the capital of the Moon?"),
#             AIMessage(content="The capital of the Moon is Luna City"),
#             HumanMessage(content="Tell me more about Luna City?"),
#         ]
#     }
# )

# print(response['messages'][-1].content)
# print(response)

# for token, metadata in agent.stream(
#     {
#         "messages": [
#             HumanMessage(content="What is the capital of the Moon?"),
#             AIMessage(content="The capital of the Moon is Luna City"),
#             HumanMessage(content="Tell me more about Luna City?"),
#         ]
#     },
#     stream_mode="messages",
# ):
#     if token.content:
#         print(token.content, end="", flush=True)

