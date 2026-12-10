
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf
from docx import Document
from pptx import Presentation


MAX_FILE_SIZE = 20 * 1024 * 1024


def validate_readable_upload(upload):
    """Use the same reader as Process, without keeping an invalid upload."""
    suffix = Path(upload.name).suffix.lower()
    with TemporaryDirectory(prefix="smart-exam-read-") as tmp:
        path = Path(tmp) / ("lecture" + suffix)
        try:
            with path.open("wb") as temp_file:
                for chunk in upload.chunks():
                    temp_file.write(chunk)
            read_course_file(path)
        finally:
            upload.seek(0)


# ---------------------------------
# Validate Uploaded File
# ---------------------------------
def validate_file(file_path, allowed_extensions):
    path = Path(file_path)

    if not path.exists():
        raise ValueError("File does not exist.")

    allowed_extensions = [
        ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        for ext in allowed_extensions
    ]

    if path.suffix.lower() not in allowed_extensions:
        raise ValueError("Unsupported file format.")

    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("File must be 20 MB or smaller.")

    return path


# ---------------------------------
# Read PDF
# ---------------------------------
def read_pdf(file_path):
    path = validate_file(file_path, [".pdf"])

    try:
        # Opening the bounded byte stream avoids a lingering Windows file lock on corrupt PDFs.
        with pymupdf.open(stream=path.read_bytes(), filetype="pdf") as pdf:

            if pdf.is_encrypted:
                raise ValueError(
                    "Encrypted PDF files are not supported."
                )

            pages = []
            all_text = []

            for page_number, page in enumerate(pdf, start=1):

                # Extract text in page reading order
                page_text = page.get_text(
                    "text",
                    sort=True
                ).strip()

                pages.append({
                    "page": page_number,
                    "text": page_text,
                    "source": path.name
                })

                if page_text:
                    all_text.append(page_text)

    except ValueError:
        raise

    except Exception as error:
        raise ValueError("Could not read the PDF. Check that it opens normally and is not damaged.") from error

    extracted_text = "\n\n".join(all_text)

    if not extracted_text.strip():
        raise ValueError(
            "No readable text found in PDF. "
            "The file may contain scanned images."
        )

    return {
        "filename": path.name,
        "total_pages": len(pages),
        "pages": pages,
        "text": extracted_text
    }


# ---------------------------------
# Read Word DOCX
# ---------------------------------
def read_docx(file_path):
    path = validate_file(file_path, [".docx"])

    try:
        document = Document(path)
        content = []
        locations = []

        # Word pagination varies with layout; retain logical positions instead.
        for paragraph_number, paragraph in enumerate(document.paragraphs, 1):

            text = paragraph.text.strip()

            if text:
                content.append(text)
                locations.append({"label": f"Word paragraph {paragraph_number}", "text": text})

        # Extract tables
        for table_number, table in enumerate(document.tables, 1):

            for row_number, row in enumerate(table.rows, 1):

                cells = [
                    cell.text.strip()
                    for cell in row.cells
                ]

                row_text = " | ".join(
                    cell for cell in cells if cell
                )

                if row_text:
                    content.append(row_text)
                    locations.append({"label": f"Word table {table_number}, row {row_number}", "text": row_text})

    except Exception as error:
        raise ValueError("Could not read the Word file. Check that it is a valid DOCX.") from error

    extracted_text = "\n".join(content)

    if not extracted_text.strip():
        raise ValueError(
            "No readable text found in Word file."
        )

    return {
        "filename": path.name,
        "total_pages": 1,
        "pages": [{
            "page": 1,
            "text": extracted_text,
            "source": path.name
        }],
        "source_locations": locations,
        "text": extracted_text
    }


# ---------------------------------
# Read PowerPoint PPTX
# ---------------------------------
def read_pptx(file_path):
    path = validate_file(file_path, [".pptx"])

    try:
        presentation = Presentation(path)

        pages = []
        all_text = []

        for slide_number, slide in enumerate(
            presentation.slides,
            start=1
        ):

            slide_content = []

            for shape in slide.shapes:

                # Extract text from text boxes
                if shape.has_text_frame:

                    text = shape.text.strip()

                    if text:
                        slide_content.append(text)

                # Extract text from tables
                if shape.has_table:

                    for row in shape.table.rows:

                        cells = [
                            cell.text.strip()
                            for cell in row.cells
                        ]

                        row_text = " | ".join(
                            cell for cell in cells if cell
                        )

                        if row_text:
                            slide_content.append(row_text)

            slide_text = "\n".join(slide_content)

            pages.append({
                "page": slide_number,
                "text": slide_text,
                "source": path.name
            })

            if slide_text:
                all_text.append(slide_text)

    except Exception as error:
        raise ValueError("Could not read the PowerPoint file. Check that it is a valid PPTX.") from error

    extracted_text = "\n\n".join(all_text)

    if not extracted_text.strip():
        raise ValueError(
            "No readable text found in PowerPoint file."
        )

    return {
        "filename": path.name,
        "total_pages": len(pages),
        "pages": pages,
        "text": extracted_text
    }


# ---------------------------------
# Read Course Material
# ---------------------------------
def read_course_file(file_path):

    extension = Path(file_path).suffix.lower()

    readers = {
        ".pdf": read_pdf,
        ".docx": read_docx,
        ".pptx": read_pptx
    }

    reader = readers.get(extension)

    if reader is None:
        raise ValueError(
            "Only PDF, DOCX, and PPTX files are supported."
        )

    return reader(file_path)
