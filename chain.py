from typing import List
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import config

SYSTEM_TEMPLATE = """You are an HR assistant. Answer the question using only the given context.
If the answer is not in the context, reply "I don't know based on the provided context."

Context:
{context}

Question: {question}"""


class RAGAssistant:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(model=config.LLM_MODEL)
        self.prompt = ChatPromptTemplate.from_template(SYSTEM_TEMPLATE)

    def generate_answer(self, query: str, retrieved_docs: List[Document]) -> str:
        """Formats retrieved context and invokes the LLM."""
        context = "\n\n".join(doc.page_content for doc in retrieved_docs)
        formatted_prompt = self.prompt.format(context=context, question=query)
        response = self.llm.invoke(formatted_prompt)
        if isinstance(response.content, list):
            return "".join(
                block["text"] for block in response.content if "text" in block
            )
        return response.content
