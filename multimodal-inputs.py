import base64
import sys
from pathlib import Path

import dotenv
from rich import print
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.chat_models import init_chat_model

dotenv.load_dotenv()

image_path = Path("image.png")

if not image_path.is_file():
    print(f"[bold red]Image file not found at {image_path}[/bold red]")
    sys.exit(1)

# Read image as bytes
img_bytes = image_path.read_bytes()

# Convert bytes to Base64
img_b64 = base64.b64encode(img_bytes).decode("utf-8")

multimodal_question = HumanMessage(
    content=[
        {
            "type": "text",
            "text": "What is in this image?"
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{img_b64}"
            }
        }
    ]
)

model = init_chat_model(
    model="openai:gpt-5.4-mini",
    use_responses_api=True,
)

agent = create_agent(model=model)

try:
    response = agent.invoke(
        {"messages": [multimodal_question]}
    )

    print(response["messages"][-1].text)

except Exception as error:
    print("[bold red]Error:[/bold red]", str(error))
    sys.exit(1)