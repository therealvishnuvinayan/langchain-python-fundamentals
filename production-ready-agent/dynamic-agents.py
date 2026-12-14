from dataclasses import dataclass

import dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.messages import HumanMessage
from rich import print

dotenv.load_dotenv()


@dataclass
class LanguageContext:
    user_language: str = "English"


@dynamic_prompt
def user_language_prompt(request: ModelRequest) -> str:
    """Generate a system prompt based on the user's language."""

    user_language = request.runtime.context.user_language
    base_prompt = "You are a helpful assistant."

    if user_language != "English":
        return f"{base_prompt} Only respond in {user_language}."

    return base_prompt


agent = create_agent(
    model="openai:gpt-5.4-mini",
    context_schema=LanguageContext,
    middleware=[user_language_prompt],
)

response = agent.invoke(
    {"messages": [HumanMessage(content="Hello, how are you?")]},
    context=LanguageContext(user_language="Irish"),
)

print(response["messages"][-1].content)