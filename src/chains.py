import os
from dotenv import load_dotenv
import streamlit as st

from langchain_groq import ChatGroq
from langchain_core.output_parsers import PydanticOutputParser

from src.schema import LegalResponse
from src.prompts import legal_prompt
from src.rag import get_retriever

# Load .env
load_dotenv()

# First try .env
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# If deployed on Streamlit Cloud
if not GROQ_API_KEY:
    try:
        GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found.")

parser = PydanticOutputParser(
    pydantic_object=LegalResponse
)

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY
)

retriever = get_retriever()


def ask_legal_assistant(question):
    docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in docs)

    chain = (
        legal_prompt.partial(
            format_instructions=parser.get_format_instructions()
        )
        | llm
        | parser
    )

    return chain.invoke({
        "context": context,
        "question": question
    })