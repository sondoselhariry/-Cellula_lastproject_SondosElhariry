from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.tools import Tool

def build_context_relevance_tool(llm):
    with open("prompts/context_relevance_prompt.txt", "r") as f:
        template = f.read()

    prompt = PromptTemplate.from_template(template)

    chain = LLMChain(llm=llm, prompt=prompt)


    # Wrap in a helper that ensures proper key structure
    def check_relevance(raw_input):
        # raw_input could be a single string or a dict, so we normalize it
        if isinstance(raw_input, dict):
            context = raw_input.get("context", "")
            question = raw_input.get("question", "")
        else:
            # If the agent just sends a string, treat it as the question
            context = ""
            question = raw_input

        return chain.run({"context": context, "question": question})

    return Tool.from_function(
        func=check_relevance,
        name="ContextRelevanceChecker",
        description="Checks if given context is relevant to a specific question"
    )
