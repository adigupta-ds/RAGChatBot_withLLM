# 🤖 RAG Chatbot with LLM

A Retrieval-Augmented Generation (RAG) chatbot built with **Python, LangChain, Hugging Face Embeddings, FAISS, Ollama, and Streamlit**.

The chatbot allows users to ask questions about **C++ concepts** and generates answers using information retrieved from a local C++ introduction document.

## 🚀 Project Overview

Large Language Models can generate useful answers, but they may sometimes provide information that is incorrect or unrelated to a specific knowledge source.

This project uses **Retrieval-Augmented Generation (RAG)** to improve the relevance of responses by retrieving relevant information from a C++ document before passing the retrieved context to a local Large Language Model.

### RAG Pipeline

```text
C++ Document
     ↓
Text Loading
     ↓
Text Chunking
     ↓
Hugging Face Embeddings
     ↓
FAISS Vector Database
     ↓
User Question
     ↓
Similarity Search
     ↓
Relevant Context
     ↓
Ollama LLM (Gemma 2:2B)
     ↓
Context-Based Answer
```

## ✨ Features

* 📄 Loads C++ content from a local text document
* ✂️ Splits the document into smaller chunks
* 🧠 Generates vector embeddings using Hugging Face
* 🔎 Performs similarity search using FAISS
* 🤖 Uses a local **Gemma 2:2B** LLM through Ollama
* 💬 Provides an interactive Streamlit chatbot interface
* ⚡ Caches the vector store to avoid recreating it unnecessarily
* 🔒 Runs the LLM locally without requiring an external LLM API

## 🛠️ Tech Stack

| Technology                     | Purpose                                |
| ------------------------------ | -------------------------------------- |
| Python                         | Core programming language              |
| Streamlit                      | Web-based chatbot interface            |
| LangChain                      | Document processing and RAG components |
| RecursiveCharacterTextSplitter | Text chunking                          |
| Hugging Face                   | Text embeddings                        |
| `all-MiniLM-L6-v2`             | Embedding model                        |
| FAISS                          | Vector similarity search               |
| Ollama                         | Local LLM inference                    |
| Gemma 2:2B                     | Language model                         |

## 📂 Project Structure

```text
RAGChatBot_withLLM/
│
├── C++_Introduction.txt
├── ragChatbotLLM.py
├── requirements.txt
└── README.md
```

### File Description

**`C++_Introduction.txt`**

Contains the C++ knowledge base used by the RAG system.

**`ragChatbotLLM.py`**

Main application containing:

* Streamlit UI
* Document loading
* Text chunking
* Embedding generation
* FAISS vector store creation
* Similarity search
* Ollama LLM integration
* Prompt construction
* Answer generation

**`requirements.txt`**

Contains the Python dependencies required to run the project.

## 🔄 How RAG Works in This Project

### 1. Document Loading

The application loads the C++ knowledge base using LangChain's `TextLoader`.

```python
loader = TextLoader(
    'C++_Introduction.txt',
    encoding="utf-8"
)

documents = loader.load()
```

### 2. Text Chunking

The document is divided into smaller chunks using `RecursiveCharacterTextSplitter`.

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)
```

This helps the retrieval system find smaller, relevant portions of the document rather than searching the entire document as one block.

### 3. Embeddings

Each text chunk is converted into a numerical vector using the Hugging Face embedding model:

```text
all-MiniLM-L6-v2
```

Embeddings represent the semantic meaning of the text as vectors.

### 4. FAISS Vector Database

The generated embeddings are stored in a FAISS vector store.

```python
db = FAISS.from_documents(
    final_documents,
    embeddings
)
```

FAISS allows the application to efficiently search for chunks that are semantically similar to the user's question.

### 5. Similarity Search

When the user asks a question, the application searches the vector database:

```python
docs = db.similarity_search(user_question)
```

The most relevant document chunks are retrieved.

### 6. Context Creation

The retrieved chunks are combined into context:

```python
context = "\n".join(
    [doc.page_content for doc in docs]
)
```

### 7. Prompt Construction

The retrieved context and user's question are inserted into a prompt instructing the LLM to answer using the provided context.

```text
Answer the question using only the context below.
```

### 8. LLM Response

The prompt is passed to the local **Gemma 2:2B** model through Ollama.

```python
llm = Ollama(model="gemma2:2b")
```

The generated response is then displayed through Streamlit.

## 🧩 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/adigupta-ds/RAGChatBot_withLLM.git
cd RAGChatBot_withLLM
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**macOS/Linux**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🦙 Install Ollama

Install Ollama from the official website:

[Ollama](https://ollama.com/?utm_source=chatgpt.com)

After installation, download the model:

```bash
ollama pull gemma2:2b
```

Make sure Ollama is running before starting the application.

## ▶️ Run the Application

Start the Streamlit application:

```bash
streamlit run ragChatbotLLM.py
```

Streamlit will provide a local URL in the terminal, usually:

```text
http://localhost:8501
```

Open the URL in your browser and start asking questions about C++.

## 💡 Example Questions

You can ask questions such as:

```text
What is C++?

What are the features of C++?

What is object-oriented programming?

What is a class in C++?

What is inheritance?

What are the basic data types in C++?
```

The chatbot retrieves relevant information from the C++ knowledge base and uses that context to generate the response.

## 🧠 Key Concepts Demonstrated

This project demonstrates practical understanding of:

* Retrieval-Augmented Generation (RAG)
* Large Language Models (LLMs)
* Text chunking
* Embeddings
* Semantic similarity
* Vector databases
* FAISS
* Prompt engineering
* Local LLM inference
* LangChain
* Streamlit

## 🔐 Why Local LLM?

Instead of depending on an external LLM API, this project uses **Ollama with Gemma 2:2B** for local inference.

Advantages include:

* No API key required for the LLM
* Local processing
* Reduced dependency on external APIs
* Useful for learning and experimenting with LLM applications

## ⚠️ Limitations

* The chatbot is currently designed specifically around the provided C++ knowledge base.
* Response quality depends on the quality and coverage of the source document.
* Smaller chunks may sometimes lack sufficient context.
* Local LLM performance depends on available hardware.
* RAG does not completely eliminate the possibility of incorrect or hallucinated responses.

## 🔮 Future Improvements

Possible improvements include:

* Support for multiple documents
* PDF document ingestion
* Conversational memory
* Source/document citations
* Improved chunking strategies
* Reranking retrieved documents
* Better prompt templates
* Retrieval evaluation
* Larger or more capable local LLMs
* Persistent FAISS vector database
* Deployment using Streamlit Cloud or another hosting platform

## 📌 Learning Outcome

Through this project, I explored how a traditional document-based question-answering system can be enhanced using **embeddings, vector similarity search, and Large Language Models**.

The project helped me understand the complete basic RAG pipeline:

```text
Document
   ↓
Chunking
   ↓
Embeddings
   ↓
Vector Database
   ↓
Retrieval
   ↓
Context
   ↓
LLM
   ↓
Answer
```

## 👨‍💻 Author

**Aditya Sagar Gupta**

GitHub:
[adigupta-ds](https://github.com/adigupta-ds?utm_source=chatgpt.com)

