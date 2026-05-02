from src.retriever import HybridRAGRetriever


def main() -> None:
    retriever = HybridRAGRetriever()
    retriever.build()
    retriever.save()
    print("Hybrid RAG index created in storage/.")


if __name__ == "__main__":
    main()
