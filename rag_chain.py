import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.runnables import RunnableSequence


# Load environment variables from .env file
load_dotenv()

# ✅ Fetch API key safely
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("❌ Missing OPENAI_API_KEY. Please add it to your .env file.")

# Set constants
DATA_DIR = "./data"
CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "text-embedding-3-small"

# ✅ Load documents (PDFs from ./data folder)
def load_documents():
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    loader = DirectoryLoader(DATA_DIR, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    print(f"✅ Loaded {len(documents)} documents.")
    return documents

# ✅ Split documents into chunks
def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Split into {len(chunks)} chunks.")
    return chunks

# ✅ Create or load Chroma vector database
def build_vectorstore(chunks):
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, api_key=OPENAI_API_KEY)
    vectordb = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=CHROMA_DIR)
    vectordb.persist()
    print("✅ Vectorstore built and saved.")
    return vectordb

# ✅ Retrieve data for query
def get_retriever():
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, api_key=OPENAI_API_KEY)
    vectordb = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    return vectordb.as_retriever(search_kwargs={"k": 3})

# ✅ Build the RAG pipeline
def build_chain():
    retriever = get_retriever()
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=OPENAI_API_KEY)

    prompt = ChatPromptTemplate.from_template("""
    You are an AI assistant. Use the following context to answer the user's question.
    If the answer is not found in the context, say "I’m not sure about that based on the available data."

    Context:
    {context}

    Question:
    {question}
    """)

    chain = (
        {"context": retriever, "question": lambda x: x["question"]}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain

# ✅ Optional: rebuild database manually
if __name__ == "__main__":
    docs = load_documents()
    chunks = split_documents(docs)
    build_vectorstore(chunks)