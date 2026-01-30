from dotenv import load_dotenv
load_dotenv()

from pypdf import PdfReader
import chromadb
from openai import OpenAI
import os

# ---- config ----
PDF_PATH = "data/P1/lease.pdf"
PROPERTY_ID = "P1"

CHUNK_SIZE = 1500
OVERLAP = 200

# ---- helpers ----
def chunk_text(text: str, chunk_size: int, overlap: int):
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
        if end == n:
            break
    return chunks

# ---- read + chunk PDF ----
reader = PdfReader(PDF_PATH)

documents = []
metadatas = []
ids = []

doc_id = 0

for page_num, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text() or ""
    page_text = " ".join(page_text.split())

    if not page_text.strip():
        continue

    chunks = chunk_text(page_text, CHUNK_SIZE, OVERLAP)

    for i, chunk in enumerate(chunks):
        documents.append(chunk)
        metadatas.append({
            "property_id": PROPERTY_ID,
            "page": page_num,
            "chunk_index": i
        })
        ids.append(f"{PROPERTY_ID}_{page_num}_{i}")
        doc_id += 1

print(f"Prepared {len(documents)} chunks")

# ---- vector DB ----
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(name="leases")

# ---- embeddings ----
openai_client = OpenAI()

collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)

print("Chunks embedded and stored")
