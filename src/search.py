import os
from dotenv import load_dotenv
from src.config import (
    DATA_DIR,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_TOP_K,
    PERSIST_DIR,
)
from src.vectorstore import FaissVectorStore
from langchain_ollama import ChatOllama

load_dotenv()


class RAGSearch:
    def __init__(
        self,
        persist_dir: str | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        llm_model: str | None = None,
        data_dir: str | None = None,
        top_k: int = DEFAULT_TOP_K,
    ):
        self.persist_dir = persist_dir or PERSIST_DIR
        self.data_dir = data_dir or DATA_DIR
        self.top_k = top_k
        self.llm_model = llm_model or os.getenv("OLLAMA_MODEL", DEFAULT_LLM_MODEL)
        self.vectorstore = FaissVectorStore(self.persist_dir, embedding_model)
        # Load or build vectorstore
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            from src.data_loader import load_all_documents
            docs = load_all_documents(self.data_dir)
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()
        # Ollama model mentioned
        self.llm = ChatOllama(
            model=self.llm_model,
            temperature=0,
            num_predict=500,
            seed=42,
            reasoning=False,
        )
        print(f"[INFO] Ollama LLM initialized: {self.llm_model}")

    def _build_prompt(self, query: str, context: str) -> str:
        return f"""Answer the question using only the provided context. Be concise and factual. If the context does not contain enough information to answer the question, say "The provided documents do not contain enough information to answer this question." Do not use outside knowledge.

Question: {query}

Context:
{context}

Answer:"""

    def search_with_context(self, query: str, top_k: int | None = None) -> dict:
        top_k = self.top_k if top_k is None else top_k
        results = self.vectorstore.query(query, top_k=top_k)
        contexts = []
        for result in results:
            metadata = result.get("metadata") or {}
            distance = result.get("distance")
            contexts.append({
                "text": metadata.get("text", ""),
                "source": metadata.get("source"),
                "page": metadata.get("page"),
                "file_type": metadata.get("file_type"),
                "chunk_id": metadata.get("chunk_id"),
                "score": float(distance) if distance is not None else None,
            })
        context = "\n\n".join(item["text"] for item in contexts if item["text"])
        if not context:
            return {"answer": "No relevant documents found.", "contexts": contexts}
        response = self.llm.invoke([self._build_prompt(query, context)])
        return {"answer": response.content, "contexts": contexts}

    def search_and_summarize(self, query: str, top_k: int = DEFAULT_TOP_K) -> str:
        return self.search_with_context(query, top_k=top_k)["answer"]


# Example usage
if __name__ == "__main__":
    rag_search = RAGSearch()
    query = "What is software architecture?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)
