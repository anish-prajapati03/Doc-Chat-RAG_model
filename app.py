import streamlit as st
import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📄",
    layout="wide"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Overall background */
    .stApp { background-color: #0f1117; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1d2e 0%, #16192a 100%);
        border-right: 1px solid #2d3154;
    }

    /* Chat messages */
    .user-bubble {
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        color: white;
        padding: 12px 18px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0 8px 20%;
        box-shadow: 0 4px 15px rgba(79,70,229,0.3);
        font-size: 15px;
        line-height: 1.5;
    }
    .ai-bubble {
        background: linear-gradient(135deg, #1e2139, #252843);
        color: #e2e8f0;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 20% 8px 0;
        border: 1px solid #3d4270;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        font-size: 15px;
        line-height: 1.5;
    }
    .avatar-user { text-align: right; font-size: 11px; color: #a0aec0; margin-bottom: 2px; }
    .avatar-ai   { text-align: left;  font-size: 11px; color: #a0aec0; margin-bottom: 2px; }

    /* Upload area */
    .upload-box {
        background: linear-gradient(135deg, #1e2139, #252843);
        border: 2px dashed #4f46e5;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin-bottom: 16px;
    }

    /* Status badges */
    .badge-ready   { background:#065f46; color:#6ee7b7; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:600; }
    .badge-pending { background:#1e3a5f; color:#93c5fd; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:600; }

    /* Source cards */
    .source-card {
        background: #1a1d2e;
        border: 1px solid #2d3154;
        border-left: 3px solid #4f46e5;
        border-radius: 8px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 13px;
        color: #cbd5e1;
    }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────────
for key, default in {
    "chat_history": [],
    "vectorstore": None,
    "pdf_name": None,
    "processing": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helpers ────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings()

@st.cache_resource(show_spinner=False)
def get_llm():
    return ChatMistralAI(model="mistral-small-2506")

def build_vectorstore(pdf_bytes: bytes, filename: str):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name
    try:
        loader = PyPDFLoader(tmp_path)
        docs   = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks   = splitter.split_documents(docs)
        vs = Chroma.from_documents(
            documents=chunks,
            embedding=get_embeddings(),
            persist_directory=f"chroma_db_{filename.replace(' ','_')}"
        )
        return vs, len(docs), len(chunks)
    finally:
        os.unlink(tmp_path)

PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful AI assistant.\n\nUse ONLY the provided context to answer the question.\n\nIf the answer is not present in the context, say: \"I could not find the answer in the document.\""""),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}")
])

def ask(query: str):
    retriever = st.session_state.vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
    )
    docs     = retriever.invoke(query)
    context  = "\n\n".join(d.page_content for d in docs)
    response = get_llm().invoke(PROMPT.invoke({"context": context, "question": query}))
    sources  = [{"page": d.metadata.get("page", "?"), "snippet": d.page_content[:180]} for d in docs]
    return response.content, sources


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📄 PDF RAG Assistant")
    st.markdown("---")

    # Status
    if st.session_state.vectorstore:
        st.markdown(f'<span class="badge-ready">✅ Ready — {st.session_state.pdf_name}</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-pending">⏳ No PDF loaded</span>', unsafe_allow_html=True)

    st.markdown("### Upload PDF")
    uploaded = st.file_uploader("Choose a PDF file", type=["pdf"], label_visibility="collapsed")

    if uploaded:
        if uploaded.name != st.session_state.pdf_name:
            with st.spinner("🔄 Processing PDF…"):
                vs, n_pages, n_chunks = build_vectorstore(uploaded.read(), uploaded.name)
                st.session_state.vectorstore = vs
                st.session_state.pdf_name    = uploaded.name
                st.session_state.chat_history = []
            st.success(f"✅ Indexed {n_pages} pages → {n_chunks} chunks")

    st.markdown("---")
    st.markdown("### How to use")
    st.markdown("1. 📤 Upload a PDF above\n2. ⏳ Wait for indexing\n3. 💬 Ask questions below")

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("---")
    st.caption("Built with LangChain · Mistral · ChromaDB")


# ── Main area ──────────────────────────────────────────────────────────────────
st.markdown("## 💬 Chat with your PDF")

# Chat history
chat_container = st.container()
with chat_container:
    if not st.session_state.chat_history:
        st.info("👆 Upload a PDF in the sidebar, then ask any question about it.")
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="avatar-user">You</div><div class="user-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="avatar-ai">🤖 AI</div><div class="ai-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
            if msg.get("sources"):
                with st.expander("📚 Source chunks", expanded=False):
                    for s in msg["sources"]:
                        st.markdown(f'<div class="source-card"><b>Page {s["page"]}</b><br>{s["snippet"]}…</div>', unsafe_allow_html=True)

# Input
st.markdown("---")
col1, col2 = st.columns([8, 1])
with col1:
    query = st.chat_input("Ask a question about your PDF…")
with col2:
    pass   # spacer

if query:
    if not st.session_state.vectorstore:
        st.warning("⚠️ Please upload a PDF first.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.spinner("🤔 Thinking…"):
            answer, sources = ask(query)
        st.session_state.chat_history.append({"role": "assistant", "content": answer, "sources": sources})
        st.rerun()