# LangChain and OpenAI Part

This file explains the part of the project that uses LangChain and the OpenAI API.

## Where LangChain Is Used

LangChain is used in:

```text
src/chatbot.py
```

The important imports are:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
```

LangChain is responsible for organizing:

- the prompt
- the OpenAI model call
- the final text output

## Where OpenAI Is Used

OpenAI is also used in:

```text
src/chatbot.py
```

This line creates the OpenAI chat model:

```python
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", OPENAI_MODEL),
    temperature=0.2,
)
```

The model name is configured in:

```text
src/config.py
```

The default model is:

```python
OPENAI_MODEL = "gpt-5.2"
```

## Where The API Key Goes

The example file is:

```text
.env.example
```

To run the project with real OpenAI generation, create a new file named:

```text
.env
```

Inside it, write:

```bash
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-5.2
```

## Full RAG Pipeline

The project works like this:

```text
Text data
→ chunking
→ embeddings
→ FAISS vector search
→ BM25 keyword search
→ hybrid retrieval
→ cross-encoder reranking
→ LangChain prompt
→ OpenAI LLM generated answer
```

## Interview Explanation

You can explain it like this:

> I built a hybrid RAG chatbot. It first retrieves relevant text using FAISS semantic search and BM25 keyword search. Then it merges the results, reranks them with a cross encoder, and sends the best context into a LangChain prompt. The final answer is generated using the OpenAI API.

