import numpy as np

from src.search import RAGSearch


class FakeVectorStore:
    def query(self, query, top_k):
        return [
            {
                "metadata": {
                    "text": "context",
                    "source": "data/pdf/a.pdf",
                    "page": 1,
                    "file_type": "pdf",
                    "chunk_id": 7,
                },
                "distance": np.float32(0.25),
            }
        ]


class FakeLLM:
    def invoke(self, messages):
        return type("Response", (), {"content": "answer"})()


def test_build_prompt_requires_grounded_answer():
    rag = object.__new__(RAGSearch)

    prompt = rag._build_prompt("What?", "context text")

    assert "only the provided context" in prompt
    assert "Do not use outside knowledge" in prompt
    assert "What?" in prompt
    assert "context text" in prompt


def test_search_with_context_casts_numpy_score_to_float():
    rag = object.__new__(RAGSearch)
    rag.vectorstore = FakeVectorStore()
    rag.llm = FakeLLM()
    rag.top_k = 5

    result = rag.search_with_context("question", top_k=1)

    assert result["answer"] == "answer"
    assert result["contexts"][0]["score"] == 0.25
    assert isinstance(result["contexts"][0]["score"], float)
