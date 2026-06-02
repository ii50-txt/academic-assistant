import re
import fitz  # PyMuPDF
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class DocumentProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", ", ", " "],
        )

    def _extract_pages(self, pdf_doc: fitz.Document, source_name: str) -> list[Document]:
        pages = []
        total = len(pdf_doc)
        for page_num in range(total):
            text = pdf_doc[page_num].get_text()
            text = re.sub(r'\s+', ' ', text).strip()
            if len(text) > 50:  # skip near-empty pages
                pages.append(Document(
                    page_content=text,
                    metadata={"source": source_name, "page": page_num + 1, "total_pages": total},
                ))
        return pages

    def load_from_bytes(self, file_bytes: bytes, filename: str) -> list[Document]:
        pdf_doc = fitz.open(stream=file_bytes, filetype="pdf")
        pages = self._extract_pages(pdf_doc, filename)
        pdf_doc.close()

        chunks = self.splitter.split_documents(pages)
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
        return chunks

    def load_from_path(self, file_path: str) -> list[Document]:
        source_name = Path(file_path).name
        pdf_doc = fitz.open(file_path)
        pages = self._extract_pages(pdf_doc, source_name)
        pdf_doc.close()

        chunks = self.splitter.split_documents(pages)
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
        return chunks
