# 📄 DocuChat — PDF RAG Chatbot

A powerful AI-powered PDF Question Answering chatbot built with LangChain, Mistral AI, ChromaDB, and Streamlit.
Upload any PDF and ask questions about it in a beautiful chat UI.

---

## 🚀 Features

- 📤 Upload any PDF directly from the UI
- 🔍 Semantic search using HuggingFace Embeddings
- 🧠 Answers powered by Mistral AI (mistral-small-2506)
- 💾 Vector storage with ChromaDB (persisted locally)
- 💬 Chat-style UI with source chunk references
- ⚡ Fast retrieval using MMR search

---

## 🗂️ Project Structure

DocuChat-RAG_model/
│
├── .env                    # API keys (never commit this)
├── .gitignore
├── requirements.txt
│
├── app.py                  # ✅ Main Streamlit UI
├── database.py             # One-time PDF indexing script (terminal)
├── main.py                 # Terminal-based RAG chatbot
│
├── document loaders/       # PDF storage folder
│   └── your_file.pdf
│
└── chroma_db_<pdf_name>/   # Auto-generated vector index

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/pdf-rag-chatbot.git
cd pdf-rag-chatbot
```

### 2. Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Create `.env` file
```env
MISTRAL_API_KEY=your_mistral_api_key_here
```
Get your free API key at: https://console.mistral.ai

### 5. Run the app
```bash
streamlit run app.py
```

---

## 🌐 Live Demo
> Coming soon / [Deploy on Streamlit Cloud](https://streamlit.io/cloud)

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Streamlit | Frontend UI |
| LangChain | RAG pipeline |
| Mistral AI | LLM responses |
| ChromaDB | Vector store |
| HuggingFace | Embeddings |
| PyPDF | PDF parsing |

---

## 📝 License
MIT License — free to use and modify.

## Author 
Anish Prajapati
