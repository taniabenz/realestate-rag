from rag_core import retrieve, answer_with_citations

q = "What is the renewal notice period?"
hits = retrieve(q, property_id="P1", doc_type="lease", k=5)
print(answer_with_citations(q, hits))
