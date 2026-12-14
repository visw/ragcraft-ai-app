from typing import List
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config


def load_pdf(file_path: str) -> List[Document]:
    """Extracts text from each page of a PDF into LangChain Document objects."""
    reader = PdfReader(file_path)
    docs = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():  # Skip empty pages
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": file_path, "page": i + 1},
                )
            )
    return docs


def split_documents(docs: List[Document]) -> List[Document]:
    """Splits documents into overlapping chunks for embedding."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        add_start_index=True,
    )
    return text_splitter.split_documents(docs)
