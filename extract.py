"""
Pull plain text out of an uploaded document (PDF / DOCX / TXT / MD).
Kept deliberately small — just enough to feed the extraction agent.
"""

import io


def text_from_upload(filename: str, data: bytes) -> str:
    name = (filename or "").lower()

    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "") for p in reader.pages]
        return "\n\n".join(pages).strip()

    if name.endswith(".docx"):
        from docx import Document
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs).strip()

    # txt, md, or anything else we'll try as utf-8 text
    try:
        return data.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""
