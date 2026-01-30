from pypdf import PdfReader

PDF_PATH = "data/P1/lease.pdf"

CHUNK_SIZE = 1500      # characters
OVERLAP = 200          # characters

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

reader = PdfReader(PDF_PATH)

all_chunks = []

for page_num, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text() or ""
    page_text = " ".join(page_text.split())  # quick cleanup (removes weird spacing)

    if not page_text.strip():
        continue

    chunks = chunk_text(page_text, CHUNK_SIZE, OVERLAP)

    for i, c in enumerate(chunks):
        all_chunks.append({
            "property_id": "P1",
            "doc_type": "lease",
            "source_file": "lease.pdf",
            "page": page_num,
            "chunk_index": i,
            "text": c
        })

print(f"Total chunks: {len(all_chunks)}")
print("Example chunk metadata:", {k: all_chunks[0][k] for k in all_chunks[0] if k != "text"})
print("\nExample chunk text (first 600 chars):\n")
print(all_chunks[0]["text"][:600])
