import streamlit as st
from rag_chain import build_chain  # our RAG pipeline
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# --- Streamlit Page Config ---
st.set_page_config(page_title="AI Knowledge Base Chatbot", page_icon="🤖", layout="wide")

# --- Header ---
st.title("🤖 AI Knowledge Base Chatbot")
st.write("Ask any question from your uploaded knowledge base documents (like PDFs).")

# --- Initialize Chat History ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Load RAG Chain ---
try:
    chain = build_chain()
except Exception as e:
    st.error(f"❌ Error initializing RAG chain: {e}")
    st.stop()

# --- Chat Input Section ---
user_question = st.text_input("💬 Ask a question", placeholder="e.g., What is Python used for?")

# --- Handle User Query ---
if user_question:
    try:
        with st.spinner("Generating answer..."):
            response = chain.invoke({"question": user_question})
        
        # Store Q&A in chat history
        st.session_state.chat_history.append(("You", user_question))
        st.session_state.chat_history.append(("Bot", response))
    except Exception as e:
        st.error(f"⚠️ Error generating response: {e}")

# --- Display Chat History ---
st.markdown("### 🕒 Conversation History")
for sender, msg in st.session_state.chat_history:
    if sender == "You":
        st.markdown(f"**🧑‍💻 {sender}:** {msg}")
    else:
        st.markdown(f"**🤖 {sender}:** {msg}")

# --- Footer ---
st.markdown("---")
st.caption("Built with 💡 LangChain, OpenAI, and Streamlit | by AI Developer")
