# Hybrid RAG Agent for Text Data

This project is a small retrieval agent that answers questions from local text files. I built it to show the main parts of a modern RAG pipeline in a simple, readable way: semantic search, vector storage, BM25 keyword search, hybrid retrieval, cross-encoder reranking, LangChain orchestration, OpenAI LLM generation, and a chatbot interface.

## What It Does

The system reads `.txt` files from the `data` folder, splits them into chunks, embeds each chunk with a sentence-transformer model, and stores the vectors in FAISS. When a user asks a question, the agent searches the data in two ways:

- Semantic search with embeddings and FAISS.
- Keyword search with BM25.

The results are merged with reciprocal-rank fusion, then a cross encoder reranks the best candidate passages. The chatbot sends the strongest passages into a LangChain prompt and uses an OpenAI chat model to generate a grounded response.

## Why This Design

Semantic search is useful when the user asks a question using different wording from the source text. BM25 is useful when exact words matter, such as product names, technical terms, abbreviations, and error codes. Combining both gives a stronger retriever than either method alone.

The cross encoder is added after retrieval because it compares the query and passage together. That makes it more accurate, but also slower. Using it only on the top candidates keeps the system practical.

LangChain is used for the generation step because it keeps the prompt, model call, and output parsing organized. OpenAI is used as the LLM layer, so the final response is generative rather than only extractive.

## Project Structure

```text
rag-agent/
  app.py                 Streamlit chatbot
  build_index.py          Manual index builder
  data/                   Text files used as the knowledge base
  storage/                Generated FAISS and BM25 indexes
  src/
    documents.py          Text loading and chunking
    retriever.py          Vector search, BM25, fusion, reranking
    chatbot.py            LangChain + OpenAI grounded generation layer
    config.py             Model and retrieval settings
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file:

```bash
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-5.2
```

## Run

```bash
python build_index.py
streamlit run app.py
```

Then open the local Streamlit URL in the browser.

## Example Questions

- What is RAG?
- Why combine semantic search with BM25?
- What does a cross encoder reranker do?
- How does this project relate to AI agents?

## Notes

The retrieval pipeline is local, but the final answer uses the OpenAI API through LangChain. If `OPENAI_API_KEY` is missing, the app still opens and shows the retrieved context, but real LLM generation requires the key.

## Pipeline Summary

```text
Text files
→ chunking
→ sentence-transformer embeddings
→ FAISS vector index
→ BM25 keyword index
→ hybrid retrieval
→ cross-encoder reranking
→ LangChain prompt
→ OpenAI LLM answer
```
