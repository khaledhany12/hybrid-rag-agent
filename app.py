import streamlit as st

from src.chatbot import RAGChatbot
from src.retriever import HybridRAGRetriever


st.set_page_config(page_title="Hybrid RAG Agent", page_icon="AI", layout="wide")


@st.cache_resource(show_spinner="Building the hybrid retrieval index...")
def load_chatbot() -> RAGChatbot:
    retriever = HybridRAGRetriever()
    retriever.ensure_ready()
    return RAGChatbot(retriever)


chatbot = load_chatbot()

st.title("Hybrid RAG Agent")
st.caption(
    "LangChain + OpenAI generation over semantic search, BM25 hybrid retrieval, "
    "and cross-encoder reranking"
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Ask me anything about the text files in the data folder.",
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the indexed text data")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        response = chatbot.answer(question)
        st.markdown(response["answer"])

        sources = response["sources"]
        if sources:
            with st.expander("Retrieved and reranked evidence"):
                for index, source in enumerate(sources, start=1):
                    st.markdown(
                        f"**{index}. {source['source']}** "
                        f"`score={source['rerank_score']:.3f}`"
                    )
                    st.write(source["text"])

    st.session_state.messages.append({"role": "assistant", "content": response["answer"]})
