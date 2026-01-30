from dotenv import load_dotenv
load_dotenv()

import chromadb
from openai import OpenAI

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection(name="leases")

openai_client = OpenAI()

QUESTION = "What is the renewal notice period in this lease?"

results = collection.query(
    query_texts=[QUESTION],
    n_results=5,
    where={"property_id": "P1"}
)

docs = results["documents"][0]
metas = results["metadatas"][0]

context_blocks = []
for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
    context_blocks.append(
        f"[Source {i}] (page={meta['page']}, chunk={meta['chunk_index']})\n{doc}"
    )

context = "\n\n".join(context_blocks)

system = (
    "You are a careful assistant. Answer the user's question using ONLY the provided sources. "
    "If the sources do not contain the answer, say you don't know. "
    "Cite sources like (Source 1), (Source 2) after the relevant sentence."
)

resp = openai_client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": f"Question: {QUESTION}\n\nSources:\n{context}"}
    ],
    temperature=0
)

print(resp.choices[0].message.content)
