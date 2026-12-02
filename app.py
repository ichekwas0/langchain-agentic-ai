import os
import requests
import streamlit as st
import certifi

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_tavily import TavilySearch


# ==========================================
# LOAD ENV VARIABLES
# ==========================================

os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

def get_secret(key):
    value = os.getenv(key)

    if not value:
        try:
            value = st.secrets[key]
        except Exception:
            value = None

    if not value:
        raise ValueError(f"Missing API key: {key}")

    return value


OPENAI_API_KEY = get_secret("OPENAI_API_KEY")
WEATHERSTACK_API_KEY = get_secret("WEATHERSTACK_API_KEY")
TAVILY_API_KEY = get_secret("TAVILY_API_KEY")


# ==========================================
# STREAMLIT PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Agentic AI Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Agentic AI Assistant")
st.markdown("Search Agent using LangChain")


# ==========================================
# SEARCH TOOL
# ==========================================

search_tool = TavilySearch(
    max_results=2,
    topic='general',
    search_depth='basic',
    api_key=TAVILY_API_KEY
)


# ==========================================
# LLM
# ==========================================

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
    api_key=OPENAI_API_KEY
)


# ==========================================
# TOOLS
# ==========================================

tools = [search_tool]


# ==========================================
# CREATE AGENT
# ==========================================

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a helpful research and weather assistant. "
        "Use Tavily Search to find factual information and identify cities. "
    )
)


# ==========================================
# UI INPUT
# ==========================================

user_query = st.text_input(
    "Enter your query:",
    placeholder="Example: Find the capital of India"
)


# ==========================================
# RUN AGENT
# ==========================================

if st.button("Run Agent"):

    if user_query.strip():

        with st.spinner("Agent is thinking..."):

            try:
                response = agent.invoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": user_query
                            }
                        ]
                    },
                    config={"recursion_limit": 10}
                )

                st.success("Response Generated")

                st.markdown("## Final Response")

                st.write(response["messages"][-1].content)

            except Exception as e:
                st.error(f"Error: {str(e)}")

    else:
        st.warning("Please enter a query.")
