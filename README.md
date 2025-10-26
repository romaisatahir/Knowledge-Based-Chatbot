# Knowledge-Base Chatbot (RAG + LangChain + Streamlit)

## Features
- Ingest PDF/TXT/MD and build a vector store (Chroma).
- Conversational Retrieval (LangChain ConversationalRetrievalChain).
- Streamlit chat UI with two modes: RAG (use KB) and OpenAI direct (no KB).
- Source citations and easy ingest workflow.

## Quickstart
1. `pip install -r requirements.txt`
2. Add `.env` with `OPENAI_API_KEY` and optional keys.
3. `python ingest.py --folder sample_docs`  # build vector DB
4. `streamlit run app.py`

## Notes
- Use your OpenAI key and choose appropriate LLM / embedding model in `.env`.


Sample chat flows

User: “What is the refund policy for product X?”
Bot: “According to page product_manual.pdf (section 3.2), refunds are accepted within 30 days for unopened items. If opened, a restocking fee of 10% applies. Would you like the exact policy text?”
Sources: product_manual.pdf (chunk 4)

User: “Summarize the onboarding process in 3 steps.”
Bot: “1) Create account with company email and validate. 2) Complete profile and select role. 3) Complete training module and pass the quiz.”
Sources: HR Handbook, OnboardingGuide.pdf

OpenAI direct example (no KB):
User: “What’s a clean Git workflow for feature branches?”
Bot (OpenAI): Detailed best practices — branching, PR descriptions, rebase vs merge.