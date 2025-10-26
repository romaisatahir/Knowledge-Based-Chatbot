# create VectorDB with Chroma

# ingest.py
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
CHROMA_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
DATA_DIR = os.getenv("DATA_DIR", "./data")  # folder where PDFs/texts are stored


def ingest_docs():
    print("🔍 Loading documents...")
    loader = DirectoryLoader(DATA_DIR, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()

    print(f"✅ Loaded {len(documents)} documents")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = splitter.split_documents(documents)

    print(f"🧩 Split into {len(texts)} text chunks")

    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, openai_api_key=OPENAI_API_KEY)
    vectordb = Chroma.from_documents(texts, embedding=embeddings, persist_directory=CHROMA_DIR)
    vectordb.persist()

    print("✅ Ingestion complete! Vector database saved at", CHROMA_DIR)


if __name__ == "__main__":
    ingest_docs()