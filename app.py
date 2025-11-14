# === app.py ===

#starting the server
#loading the agent
#running the agent on user input
#returning output to the web page


from flask import Flask, render_template, request
from langchain_community.llms import Ollama
from tools.context_presence_judge import build_context_presence_tool
from tools.web_search_tool import WebSearchTool
from tools.context_relevance_checker import build_context_relevance_tool
from tools.context_splitter import build_context_splitter_tool
from agent.agent_runner import build_agent

app = Flask(__name__)

# === Initialize LLM and Tools ===
llm = Ollama(model="llama3")
tools = [
    build_context_presence_tool(llm),
    WebSearchTool,
    build_context_relevance_tool(llm),
    build_context_splitter_tool(llm)
]
agent_executor = build_agent(llm, tools)

@app.route("/", methods=["GET", "POST"])
def index():
    final_answer = None
    trace = ""

    if request.method == "POST":
        user_input = request.form["user_input"]

        try:
            # Collect stdout while agent is thinking
            import io
            import sys
            old_stdout = sys.stdout
            sys.stdout = mystdout = io.StringIO()

            result = agent_executor.invoke({"input": user_input})

            sys.stdout = old_stdout
            trace = mystdout.getvalue()
            final_answer = result.get("output")

        except Exception as e:
            final_answer = f"Error: {str(e)}"

    return render_template("index.html", final_answer=final_answer, trace=trace)

if __name__ == "__main__":
    app.run(debug=True)
