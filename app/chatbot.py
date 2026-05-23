import os
import boto3
from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda,
    RunnableParallel
)
from langchain_core.output_parsers import (
    StrOutputParser
)

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    try:
        ssm = boto3.client('ssm', region_name='us-east-1')
        parameter = ssm.get_parameter(Name='/myapp/GOOGLE_API_KEY', WithDecryption=True)
        os.environ["GOOGLE_API_KEY"] = parameter['Parameter']['Value']
    except Exception as e:
        print(f"AWS SSM Credential fetch failed: {e}")

FAISS_PATH = "../my_faiss_db"

# Matched model for AWS
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

vector_store = FAISS.load_local(
    FAISS_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3}
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.5
)

prompt = PromptTemplate(
    template="""
You are a helpful assistant.

Study the {context}
and answer the {question}.

If information is unavailable,
say: information not available.
""",
    input_variables=["context", "question"]
)

parallel_chain = RunnableParallel(
    context=retriever | RunnableLambda(
        lambda docs: "\n\n".join(
            [doc.page_content for doc in docs]
        )
    ),
    question=RunnablePassthrough()
)

parser = StrOutputParser()
llm_chain = prompt | llm | parser
chain = parallel_chain | llm_chain