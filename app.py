from src.search import RAGSearch


# Example usage
if __name__ == "__main__":

    rag_search = RAGSearch()
    query = "Question?"
    summary = rag_search.search_and_summarize(query, top_k=5)
    print("Summary:", summary)



