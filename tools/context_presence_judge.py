from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.tools import Tool

def build_context_presence_tool(llm):
    # Load your prompt template
    with open("prompts/context_judge_prompt.txt", "r") as f:
        template = f.read()

    prompt = PromptTemplate.from_template(template)


    chain = LLMChain(llm=llm, prompt=prompt)

    # Wrap chain into a reusable tool
    return Tool.from_function(
        func=chain.run,
        name="ContextPresenceJudge",
        description="Checks if context is present in user input"
    )

    
