from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.tools import Tool

def build_context_splitter_tool(llm):
    with open("prompts/context_splitter_prompt.txt", "r") as f:
        template = f.read()

    prompt = PromptTemplate.from_template(template)

    chain = LLMChain(llm=llm, prompt=prompt)


    return Tool.from_function(
        func=chain.run,
        name="ContextSplitter",
        description="Splits user message into background context and question"
    )
