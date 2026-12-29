from rag_pipeline import build_rag_chain, get_vector_store

vector_store = get_vector_store()
print(f"Loaded vector store with {vector_store._collection.count()} chunks.")

rag_chain = build_rag_chain(vector_store)

while True:
    query = input("\nAsk a question: ")
    if query.lower() == "exit":
        break

    response = rag_chain.invoke(query)
    print("Response:", response)
