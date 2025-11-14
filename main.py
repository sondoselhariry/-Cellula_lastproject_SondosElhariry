from langchain_community.llms import Ollama
from tools.context_presence_judge import build_context_presence_tool
from tools.web_search_tool import WebSearchTool
from tools.context_relevance_checker import build_context_relevance_tool
from tools.context_splitter import build_context_splitter_tool
from agent.agent_runner import build_agent

# === Initialize LLM ===
llm = Ollama(model="llama3")

# === Tools ===
tools = [
    build_context_presence_tool(llm),
    WebSearchTool,
    build_context_relevance_tool(llm),
    build_context_splitter_tool(llm)
]

# === Build AgentExecutor ===
agent_executor = build_agent(llm, tools)

# === Interactive Loop ===
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    print("\nThinking...\n")
    try:
        final_answer = agent_executor.invoke({"input": user_input})
        print("Bot:", final_answer["output"])
    except Exception as e:
        print("Error:", str(e))
