import requests
from dotenv import load_dotenv
import os
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

search_tool = TavilySearch(max_results=2, topic='general', search_depth='basic')

tools = [search_tool]

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=OPENAI_API_KEY,
)

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a helpful research assistant. "
        "Use the search tool to find accurate information. "

    )
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user", 
                "content": "Latest AI Developments"
            }
        
        ]
    
    
    },
    config={'recursion_limit': 10}
    
)

# Extract final response
print(result["messages"][-1].content)