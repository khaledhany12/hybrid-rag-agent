# Hybrid RAG Agent Chatbot

## Project Summary

I built a hybrid Retrieval Augmented Generation chatbot that answers questions from local text documents. The system combines semantic vector search, BM25 keyword search, cross-encoder reranking, LangChain orchestration, and OpenAI LLM generation.

## Tech Stack

- Python
- Streamlit
- LangChain
- OpenAI API
- Sentence Transformers
- FAISS vector store
- BM25 keyword retrieval
- Cross-encoder reranker

## Main Features

- Loads text files as a knowledge base.
- Splits long documents into smaller chunks.
- Creates embeddings for semantic search.
- Stores embeddings in a FAISS vector index.
- Uses BM25 for keyword-based retrieval.
- Combines semantic and keyword retrieval using hybrid search.
- Reranks candidate passages using a cross encoder.
- Sends the best retrieved context to an OpenAI model through LangChain.
- Displays the system as an interactive Streamlit chatbot.

## RAG Pipeline

```text
Text documents
→ chunking
→ embeddings
→ FAISS vector search
→ BM25 keyword search
→ hybrid retrieval
→ cross-encoder reranking
→ LangChain prompt
→ OpenAI LLM answer
→ Streamlit chatbot
```

## What I Learned

This project helped me understand how production-style RAG systems are structured. I learned why semantic search and keyword search are both useful, how reranking improves retrieval quality, and how an LLM can be grounded with external context instead of answering from memory only.

## How I Would Improve It

- Add PDF and DOCX document support.
- Add source citations in the final answer.
- Add evaluation metrics for retrieval quality.
- Add conversation memory.
- Deploy the chatbot online.
- Connect it to a larger knowledge base.

## Short CV Description

Built a hybrid RAG chatbot using FAISS semantic search, BM25 keyword retrieval, cross-encoder reranking, LangChain, and the OpenAI API to generate grounded answers from local text documents.

## Interview Explanation

I designed the project as a full RAG pipeline. First, the system loads and chunks documents. Then it creates embeddings and stores them in FAISS for semantic search. In parallel, it builds a BM25 index for keyword search. When a user asks a question, both retrievers return candidates, the results are merged, and a cross encoder reranks the best passages. Finally, the top context is sent into a LangChain prompt, and the OpenAI model generates the final answer.

