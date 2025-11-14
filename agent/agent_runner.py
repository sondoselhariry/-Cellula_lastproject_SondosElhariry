from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool 
from langchain.prompts import PromptTemplate
from langchain.agents.react.agent import create_react_agent
from langchain.agents import AgentExecutor



def build_agent(llm, tools):
    tool_names = ", ".join([tool.name for tool in tools]) 
    custom_react_prompt = PromptTemplate.from_template("""
You are a reasoning AI agent that uses tools to help users.
Your available tools are:
{tools}

Tool names: {tool_names}

Follow this reasoning and acting format carefully:

Question: the input question you must answer
Thought: reason about what to do next
Action: choose one of [{tool_names}]
Action Input: the input for that action
Observation: the result of that action
(Repeat Thought/Action/Observation as needed)

If you already have enough information to answer the user's question, you MUST skip any tool and respond with:

Thought: I now know the final answer  
Final Answer: [your complete and clear answer to the user's question]

Do NOT try to check context again once you've done so.


Never output "Action: None" or "Action: thinking".
If no tool is required, go straight to the Final Answer.

Begin!

{agent_scratchpad}
Question: {input}
""")

	

  # Build ReAct agent manually
    react_agent = create_react_agent(llm=llm, tools=tools, prompt=custom_react_prompt)
    executor = AgentExecutor(agent=react_agent, tools=tools, verbose=True, handle_parsing_errors=True)
    return executor