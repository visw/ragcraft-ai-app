import config
from ingestion import load_pdf, split_documents
from vector_store import VectorStoreManager
from chain import RAGAssistant


def build_index(vector_manager: VectorStoreManager, file_path: str):
    """Ingestion pipeline: Load -> Split -> Embed & Store."""
    print(f"Loading {file_path}...")
    raw_docs = load_pdf(file_path)
    chunks = split_documents(raw_docs)
    ids = vector_manager.add_documents(chunks)
    print(f"Indexed {len(ids)} chunks successfully.")


def main():
    # 1. Initialize components
    vector_manager = VectorStoreManager()
    assistant = RAGAssistant()

    # 2. Build the knowledge base
    build_index(vector_manager, config.PDF_PATH)

    # 3. Query loop
    query = "Hi"
    print(f"\nQuery: {query}")
    
    relevant_docs = vector_manager.search(query)
    answer = assistant.generate_answer(query, relevant_docs)
    
    print(f"\nAnswer:\n{answer}")


if __name__ == "__main__":
    main()
