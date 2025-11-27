# extractors.py
import io
from docx import Document
import pdfplumber
import nltk
from nltk.tokenize import sent_tokenize

nltk.download('punkt', quiet=True)

def extract_text_from_docx_bytes(b: bytes) -> str:
    f = io.BytesIO(b)
    doc = Document(f)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)

def extract_text_from_pdf_bytes(b: bytes) -> str:
    f = io.BytesIO(b)
    texts = []
    with pdfplumber.open(f) as pdf:
        for i, page in enumerate(pdf.pages):
            page_text = page.extract_text() or ""
            texts.append((i+1, page_text))
    joined = "\n\n".join([f"[page:{p}]\n{t}" for p,t in texts if t.strip()])
    return joined

def detect_and_extract(blob_name: str, bytes_data: bytes) -> str:
    ln = blob_name.lower()
    if ln.endswith('.pdf'):
        return extract_text_from_pdf_bytes(bytes_data)
    if ln.endswith('.docx'):
        return extract_text_from_docx_bytes(bytes_data)
    if ln.endswith('.txt'):
        return bytes_data.decode('utf-8', errors='ignore')
    raise ValueError(f"Unsupported file type for {blob_name}")

def chunk_text_by_sentences(text: str, max_words=700, overlap_words=100):
    sentences = sent_tokenize(text)
    chunks = []
    current = []
    current_words = 0
    for s in sentences:
        wcount = len(s.split())
        if current_words + wcount <= max_words or not current:
            current.append(s)
            current_words += wcount
        else:
            chunks.append(" ".join(current))
            if overlap_words > 0:
                last_words = " ".join(" ".join(current).split()[-overlap_words:])
                current = [last_words, s]
                current_words = len(last_words.split()) + wcount
            else:
                current = [s]
                current_words = wcount
    if current:
        chunks.append(" ".join(current))
    return chunks
