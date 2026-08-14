import pymupdf


def load_pdf(pdf_path: str) -> str:

    doc = pymupdf.open(pdf_path)

    text = ""

    for page in doc:
        text += page.get_text()

    doc.close()

    return text