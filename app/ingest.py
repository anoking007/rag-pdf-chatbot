import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

load_dotenv()

PDF_FOLDER = "../pdf_folder"
FAISS_PATH = "../my_faiss_db"

print("Loading PDFs...")
loader = DirectoryLoader(PDF_FOLDER, glob="*.pdf", loader_cls=PyPDFLoader)
docs = loader.load()
print(f"Loaded {len(docs)} pages")

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_documents(docs)
print(f"Total chunks: {len(chunks)}")

# Use the current active model to get a fresh API quota
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vector_store = None

print(f"Processing {len(chunks)} chunks individually to prevent list-aggregation errors...")
for i, chunk in enumerate(chunks):
    print(f"Processing chunk {i + 1} of {len(chunks)}...")
    
    if vector_store is None:
        vector_store = FAISS.from_documents([chunk], embeddings)
    else:
        vector_store.add_documents([chunk])
        
    # Prevent hitting rate limits
    time.sleep(0.5) 

vector_store.save_local(FAISS_PATH)
print("Done! All chunks safely indexed.")