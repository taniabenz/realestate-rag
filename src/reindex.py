from rag_core import index_pdf

n = index_pdf("data/P1/lease.pdf", property_id="P1", doc_type="lease")
print(f"Indexed {n} chunks")
