from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAIError
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from .config import OPENAI_MODEL
from .retriever import HybridRAGRetriever


load_dotenv()


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful RAG assistant. Answer only from the provided context. "
            "If the context is not enough, say that the indexed documents do not contain enough information. "
            "Keep the answer clear, practical, and concise.",
        ),
        (
            "human",
            "Question:\n{question}\n\nRetrieved context:\n{context}\n\nAnswer:",
        ),
    ]
)


class RAGChatbot:
    def __init__(self, retriever: HybridRAGRetriever) -> None:
        self.retriever = retriever
        self.llm_chain = self._build_llm_chain()

    def answer(self, question: str) -> dict[str, object]:
        question = question.strip()
        if not question:
            return {"answer": "Ask a question about the indexed text data.", "sources": []}

        passages = self.retriever.retrieve(question)
        if not passages:
            return {
                "answer": "I could not find enough matching context in the text data.",
                "sources": [],
            }

        context = "\n\n".join(
            f"Source: {passage['source']}\n{passage['text']}" for passage in passages[:3]
        )
        answer = self._generate_answer(question, context)

        return {"answer": answer, "sources": passages}

    def _build_llm_chain(self):
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key or api_key == "your_openai_api_key_here" or not api_key.startswith("sk-"):
            return None

        llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", OPENAI_MODEL),
            temperature=0.2,
        )
        return RAG_PROMPT | llm | StrOutputParser()

    def _generate_answer(self, question: str, context: str) -> str:
        if self.llm_chain is None:
            return (
                "OpenAI generation is configured in the code, but OPENAI_API_KEY is not set. "
                "After adding a real key that starts with `sk-`, this response will be generated "
                "by the LangChain + OpenAI LLM layer using the retrieved context below.\n\n"
                f"Retrieved context preview: {context[:900]}"
            )

        try:
            return self.llm_chain.invoke({"question": question, "context": context})
        except OpenAIError as error:
            return (
                "The retrieval pipeline worked, but the OpenAI generation step failed. "
                "Check that your `.env` file contains a real OpenAI API key, not the example placeholder.\n\n"
                f"OpenAI error: {error}"
            )
