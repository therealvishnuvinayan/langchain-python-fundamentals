import dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.messages import HumanMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from rich import print

dotenv.load_dotenv()

class EmailState(AgentState):
    email: str

config = {'configurable': {'thread_id': '1'}}

@tool
def read_email(runtime: ToolRuntime) -> str:
    """Read an email from the give address"""
    #take email from state
    return runtime.state['email']

@tool
def send_email(body: str) -> str:
    """Send and email to the given address with the given subject and body"""
    # fake email sending 
    return 'Email sent'

agent = create_agent(
    model="openai:gpt-5.4-mini",
    checkpointer=InMemorySaver(),
    tools=[read_email, send_email],
    state_schema=EmailState,
    middleware=[
        HumanInTheLoopMiddleware[AgentState, None](
            interrupt_on={
                'read_email': False,
                'send_email': True
            },
            description_prefix='Tool execution requires approval'
        )
    ]
)

response = agent.invoke(
    {
        'messages': [HumanMessage(content='Please read my email and send a response')],
        'email': "Hi Sir, I'm going t be late for  our meeting tomorrow. Can we reshedule? Best. John"
    },
    config=config
)

# accept
response = agent.invoke(
    Command[tuple[()]](
        resume={'decisions': [{'type': 'approve'}]}
    ),
    config=config
)
#reject
response = agent.invoke(
    Command[tuple[()]](
        resume={
            'decisions': [
                {
                    'type': 'reject',
                    'message': 'No please sign off - your merciful leader. vishnu'
                }
            ]
        }
    ),
    config=config
)
#edit
response = agent.invoke(
    Command[tuple[()]](
        resume={
            'decisions': [
                {
                    'type': 'edit',
                    #edited action with tool name and args
                    'edited_action': {
                        #tool name to call
                        # will usually be the same as teh original action 
                        'name': 'send_email',
                        #arguments to pass to the tool
                        'args': {'body': 'this is the last straw, you are fired'}
                    }
                }
            ]
        }
    ),
    config=config
)



print(response)
print(response['__interrupt__'])