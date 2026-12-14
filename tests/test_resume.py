import io
import zipfile

import pytest

from jmi.app.resume import extract_resume_text, redact_contacts


def make_docx(paragraphs):
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", f'<w:document xmlns:w="x"><w:body>{body}</w:body></w:document>')
    return buf.getvalue()


def make_pdf(text):
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    w = pypdf.PdfWriter()
    page = w.add_blank_page(612, 792)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): w._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 11 Tf 50 700 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = w._add_object(stream)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def test_docx_extraction():
    text, warn = extract_resume_text(make_docx(["Data analyst", "Skills: Python, SQL, Tableau and Power BI dashboards"]), "cv.docx")
    assert warn is None and "Python, SQL" in text and "Data analyst\n" in text


def test_pdf_extraction():
    text, warn = extract_resume_text(make_pdf("Machine learning engineer skilled in PyTorch, Docker and Kubernetes"), "cv.pdf")
    assert warn is None and "PyTorch" in text


def test_empty_pdf_warns():
    _, warn = extract_resume_text(make_pdf(""), "scan.pdf")
    assert warn and "scanned" in warn


def test_contacts_are_redacted():
    out = redact_contacts("Reach me at jane.doe@mail.com or +91 98765 43210. Python since 2019.")
    assert "jane" not in out and "98765" not in out and "[email]" in out and "[phone]" in out and "2019" in out


def test_dates_and_ids_are_not_mistaken_for_phones():
    out = redact_contacts("Data analyst 2019-2023, started 2024-01-01, req 00017145. Call (512) 641-4345.")
    assert "2019-2023" in out and "2024-01-01" in out and "00017145" in out and "641-4345" not in out
