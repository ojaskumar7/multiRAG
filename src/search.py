import os
from dotenv import load_dotenv
from src.vectorstore import FaissVectorStore
from langchain_ollama import ChatOllama

load_dotenv()


class RAGSearch:
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "gemma2:2b"):
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)
        # Load or build vectorstore
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            from src.data_loader import load_all_documents
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()
        # Ollama model mentioned
        self.llm = ChatOllama(model=self.llm_model, temperature=0, max_tokens=500)
        print(f"[INFO] Ollama LLM initialized: {llm_model}")

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        results = self.vectorstore.query(query, top_k=top_k)
        texts = [r["metadata"].get("text", "")
                 for r in results if r["metadata"]]
        context = "\n\n".join(texts)
        if not context:
            return "No relevant documents found."
        prompt = f"""Provide a detailed, expanded summary (around 200-350 words) for the query: '{query}'.\n\nPlease include key points, brief examples, implications, and any relevant definitions. If the context is limited, still give an in-depth explanation based on the available information.\n\nContext:\n{context}\n\nDetailed Summary:"""
        response = self.llm.invoke([prompt])
        return response.content


# Example usage
if __name__ == "__main__":
    rag_search = RAGSearch()
    query = "What is software architecture?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)
