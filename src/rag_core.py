from dotenv import load_dotenv
load_dotenv()

from pypdf import PdfReader
import chromadb
from openai import OpenAI


CHUNK_SIZE = 1500
OVERLAP = 200
DB_PATH = "chroma_db"
COLLECTION_NAME = "leases"


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP):
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if end == n:
            break
    return chunks


def index_pdf(pdf_path: str, property_id: str, doc_type: str):
    """Read PDF -> chunk -> store in Chroma with metadata."""
    reader = PdfReader(pdf_path)

    documents, metadatas, ids = [], [], []

    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_text = " ".join(page_text.split())
        if not page_text.strip():
            continue

        chunks = chunk_text(page_text)

        for i, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({
                "property_id": property_id,
                "doc_type": doc_type,
                "page": page_num,
                "chunk_index": i
            })
            ids.append(f"{property_id}_{doc_type}_{page_num}_{i}")

    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    # delete old chunks for this property+doc_type (so re-index is idempotent)
    collection.delete(
        where={
            "$and": [
                {"property_id": property_id},
                {"doc_type": doc_type},
            ]
        }
    )

    collection.add(documents=documents, metadatas=metadatas, ids=ids)

    return len(documents)


def retrieve(question: str, property_id: str, doc_type: str, k: int = 5):
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)

    results = collection.query(
    query_texts=[question],
    n_results=k,
    where={
        "$and": [
            {"property_id": property_id},
            {"doc_type": doc_type}
        ]
    }
)


    docs = results["documents"][0]
    metas = results["metadatas"][0]
    return list(zip(docs, metas))


def answer_with_citations(question: str, retrieved, model: str = "gpt-4o-mini"):
    """Use ONLY retrieved chunks to answer. Returns answer text."""
    openai_client = OpenAI()

    context_blocks = []
    for i, (doc, meta) in enumerate(retrieved, start=1):
        context_blocks.append(
            f"[Source {i}] (page={meta['page']}, chunk={meta['chunk_index']})\n{doc}"
        )
    context = "\n\n".join(context_blocks)

    system = (
        "You are a careful assistant. Answer using ONLY the provided sources. "
        "If the sources do not contain the answer, say you don't know. "
        "Cite sources like (Source 1) after the relevant sentence."
    )

    resp = openai_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Question: {question}\n\nSources:\n{context}"}
        ],
        temperature=0
    )
    return resp.choices[0].message.content
