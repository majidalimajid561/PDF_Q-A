# 📄 PDF Q&A — RAG App

A retrieval-augmented generation (RAG) app that answers questions about your PDF.
Upload a PDF, ask a question, get a grounded answer with source citations.

**Live demo:** https://pdfq-a-jdget8jewh5sesi7bv6dtp.streamlit.app/  

---

## ✨ Features

- **Upload any PDF** — 1 to dozens of pages
- **Grounded answers** — the model answers *only* from your document
- **"I don't know" behavior** — refuses to answer when the context doesn't contain the answer
- **Source citations** — each answer shows which page the chunk came from
- **Per-user isolation** — each browser session has its own vector store (no data leak between users)
- **Chat history** — persists across messages in the session
- **Free to run** — free embeddings (local) + free LLM (Groq free tier)

---

## 🎯 What It Does
1. **Load** — `PyPDFLoader` reads the PDF → one `Document` per page
2. **Split** — `RecursiveCharacterTextSplitter` chunks into 500-char pieces (100 overlap)
3. **Embed** — `all-MiniLM-L6-v2` converts each chunk to a vector (384 floats)
4. **Store** — Chroma stores vectors + text + metadata (in-memory, per session)
5. **Retrieve** — the question is embedded → top 4 similar chunks are fetched
6. **Answer** — Groq's `openai/gpt-oss-120b` answers using only the retrieved context

---


**Isolation model:** the embedding model and LLM are cached globally (`@st.cache_resource`); the retriever and chat history live in `st.session_state` — **per browser session**.

---

## 🛠️ Tech Stack

| Component | Tool | Cost |
|-----------|------|------|
| UI | Streamlit | Free |
| Orchestration | LangChain | Free |
| PDF loader | `PyPDFLoader` (pypdf) | Free |
| Splitter | `RecursiveCharacterTextSplitter` | Free |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers, local CPU) | Free |
| Vector store | Chroma (in-memory) | Free |
| LLM | Groq — `openai/gpt-oss-120b` | Free tier (~1,000 req/day) |
| Hosting | Streamlit Community Cloud | Free |

---

## 🚀 Run Locally

### 1. Clone the repo

```bash
git clone https://github.com/majidalimajid561/PDF_Q-A.git

cd PDF_Q-A

2. Install dependencies
pip install -r requirements.txt

3. Add your Groq API key
GROQ_API_KEY=gsk_your_key_here

4.Run
streamlit run app.py
```

---
``` bash
## 📁 Project Structure
PDF-Q&A-rag/
├── app.py               # the Streamlit app (all code)
├── requirements.txt     # packages (CPU-only PyTorch)
├── .gitignore           # ignores .env, secrets, venv, caches
└── README.md  
```   
## ⚠️ Known Limitations
In-memory vector store — the indexed PDF is lost on app restart or when the session ends. That's expected for the free tier (ephemeral storage).

Free tier limits — Streamlit Cloud: ~1 GB RAM, sleeps after 12h idle. Groq: ~1,000 requests/day.

Scanned / image-only PDFs will not work — PyPDFLoader(extract_images=False) reads text only.

Single-document per session — uploading a new PDF resets the chat and re-indexes.

No authentication — st.session_state isolates sessions but there's no login. For real users: add auth + persistent per-user storage.

## License
* **Code:** Licensed under the [MIT License](LICENSE).


## 👨‍💻 Author: Majid Mehmood

if you find this project useful, don't forget give ⭐!