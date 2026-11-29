"""Unit tests for reading uploaded resumes (PDF and DOCX) before any LLM call."""

import sys
from io import BytesIO
from pathlib import Path

import pymupdf
import pytest
from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from document_reader import DocumentReadError, read_resume  # noqa: E402

TEXT = "Jane Doe\nData Scientist Intern, Relecloud\nBuilt a churn model in Python and SQL for 2M customers."


def make_pdf(text: str, pages: int = 1) -> bytes:
    document = pymupdf.open()
    for _ in range(pages):
        page = document.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    return document.tobytes()


def make_docx(text: str, table: list[list[str]] | None = None) -> bytes:
    document = Document()
    for line in text.splitlines():
        document.add_paragraph(line)
    if table:
        grid = document.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, value in enumerate(row):
                grid.cell(r, c).text = value
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_pdf_text_layer_is_read_without_ocr():
    pages = read_resume("resume.pdf", make_pdf(TEXT))
    assert len(pages) == 1 and pages[0].method == "pdf_text"
    assert "churn model" in pages[0].text


def test_docx_paragraphs_and_tables_are_read_in_order():
    pages = read_resume("resume.docx", make_docx(TEXT, table=[["Skills", "Python, SQL, Tableau"]]))
    assert pages[0].method == "docx_text"
    lines = pages[0].text.splitlines()
    assert lines[0] == "Jane Doe" and lines[-1] == "Skills | Python, SQL, Tableau"


@pytest.mark.parametrize("filename, content, code", [
    ("resume.pdf", b"", "empty_file"),
    ("resume.txt", b"plain text", "unsupported_type"),
    ("resume.pdf", b"not a pdf at all", "invalid_pdf"),
    ("resume.docx", b"not a zip", "invalid_docx"),
])
def test_invalid_uploads_are_rejected_with_a_code(filename, content, code):
    with pytest.raises(DocumentReadError) as error:
        read_resume(filename, content)
    assert error.value.code == code


def test_pdf_page_limit():
    with pytest.raises(DocumentReadError) as error:
        read_resume("resume.pdf", make_pdf(TEXT, pages=11))
    assert error.value.code == "too_many_pages" and error.value.status_code == 413


def test_document_with_almost_no_text_is_unreadable():
    with pytest.raises(DocumentReadError) as error:
        read_resume("resume.docx", make_docx("Hi"))
    assert error.value.code == "unreadable_resume"
