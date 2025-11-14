
from langchain.tools import Tool
import requests
import os

from dotenv import load_dotenv
load_dotenv()



def simple_search(query):
    """Calls the Tavily web search API and returns the top result."""
    res = requests.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"},
        json={"query": query}
    )
    return res.json()["results"][0]["content"]
WebSearchTool = Tool.from_function(
    func=simple_search,
    name="WebSearchTool",
    description="Searches the web to retrieve missing context"
)

