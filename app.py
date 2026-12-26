import os
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

st.set_page_config(page_title="PDF Q&A", page_icon="📄", layout="wide")
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="PDF Q&A", page_icon="📄", layout="wide")

# ═══════════════════════════════════════════
# SHARED — cached globally (stateless)
# ═══════════════════════════════════════════
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@st.cache_resource
def get_llm():
    # read the key: .env first (local), then st.secrets (cloud)
    api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")

    if not api_key:
        st.error(
            "⚠️ GROQ_API_KEY is missing.\n\n"
            "• Local: add `GROQ_API_KEY=gsk_...` to your `.env` file\n"
            "• Streamlit Cloud: add it in Settings → Secrets"
        )
        st.stop()

    return ChatGroq(
        model="openai/gpt-oss-120b",   # Groq's current free chat model
        temperature=0,
        api_key=api_key,               # ← the key is passed here
    )

# ═══════════════════════════════════════════
# SIDEBAR — document upload + indexing
# ═══════════════════════════════════════════
with st.sidebar:
    st.title("📄 Documents")

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded and st.button("Index PDF", type="primary"):

        with st.spinner("Loading + splitting + embedding..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name

            docs = PyPDFLoader(tmp_path, extract_images=False).load()
            chunks = RecursiveCharacterTextSplitter(
                chunk_size=500, chunk_overlap=100, add_start_index=True,
            ).split_documents(docs)

            vectorstore = Chroma.from_documents(chunks, get_embeddings())
            st.session_state.retriever = vectorstore.as_retriever(
                search_kwargs={"k": 4}
            )
            st.session_state.n_pages = len(docs)
            st.session_state.n_chunks = len(chunks)
            st.session_state.filename = uploaded.name
            st.session_state.messages = []   # reset chat for new doc

        st.success(f"✅ Indexed **{uploaded.name}**")

    # show stats
    if st.session_state.get("retriever") is not None:
        st.divider()
        st.caption(f"**Document:** {st.session_state.filename}")
        col1, col2 = st.columns(2)
        col1.metric("Pages", st.session_state.n_pages)
        col2.metric("Chunks", st.session_state.n_chunks)

        if st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()

# ═══════════════════════════════════════════
# MAIN AREA — chat
# ═══════════════════════════════════════════
st.title("📄 PDF Q&A")
st.caption("Upload a PDF in the sidebar → ask questions in the chat.")

if st.session_state.get("retriever") is None:
    st.info("👈 Upload a PDF and click **Index PDF** to start.")
    st.stop()

# ── init chat history ──
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── display history ──
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── build the chain (per session) ──
def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata.get('source')}, p.{d.metadata.get('page', '?')}] "
        f"{d.page_content}"
        for d in docs
    )

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below. "
     "If the answer is not in the context, say exactly: "
     "'I don't know based on the provided document.' "
     "Never invent numbers, names, or dates.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])

llm = get_llm()
parser = StrOutputParser()

chain = (
    {"context": st.session_state.retriever | format_docs,
     "question": RunnablePassthrough()}
    | prompt
    | llm
    | parser
)

# ── handle new input ──
if question := st.chat_input("Ask a question about your PDF..."):

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching and answering..."):
            try:
                answer = chain.invoke(question)
            except Exception as e:
                answer = f"⚠️ Error: {e}"
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
   

