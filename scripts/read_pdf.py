from pypdf import PdfReader

pdf_path = "data/P1/lease.pdf"
reader = PdfReader(pdf_path)

print("Pages:", len(reader.pages))
print(reader.pages[0].extract_text()[:1500])