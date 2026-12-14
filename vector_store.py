from typing import List
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import config


class VectorStoreManager:
    def __init__(self):
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=config.EMBEDDING_MODEL
        )
        self.store = InMemoryVectorStore(self.embeddings)

    def add_documents(self, chunks: List[Document]) -> List[str]:
        """Embeds and stores document chunks."""
        return self.store.add_documents(documents=chunks)

    def search(self, query: str, k: int = config.TOP_K_RESULTS) -> List[Document]:
        """Retrieves the top-k most relevant chunks for a query."""
        return self.store.similarity_search(query=query, k=k)
