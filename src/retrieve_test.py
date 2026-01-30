from dotenv import load_dotenv
load_dotenv()

import chromadb

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection(name="leases")

query = "renewal notice period"

results = collection.query(
    query_texts=[query],
    n_results=5,
    where={"property_id": "P1"}
)

print("Query:", query)
print("\nTop results:\n")

for i, doc in enumerate(results["documents"][0]):
    meta = results["metadatas"][0][i]
    print(f"Result {i+1} | Page: {meta['page']} | Chunk: {meta['chunk_index']}")
    print(doc[:450])
    print("-" * 60)
