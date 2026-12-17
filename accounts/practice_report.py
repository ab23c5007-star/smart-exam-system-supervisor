"""Printable, unofficial practice results without an answer key."""
import io

import pymupdf
from django.template.loader import render_to_string


def build_practice_result_pdf(chapter_title, student_name, result):
    html = render_to_string("practice_result_pdf.html", {
        "chapter_title": chapter_title, "student_name": student_name, "result": result,
    })
    return _build_pdf(html)


def build_class_exam_result_pdf(student_name, result):
    html = render_to_string("class_exam_result_pdf.html", {"student_name": student_name, "result": result})
    return _build_pdf(html)


def _build_pdf(html):
    output = io.BytesIO()
    page = pymupdf.paper_rect("a4")
    content = pymupdf.Rect(45, 45, page.width - 45, page.height - 45)
    story = pymupdf.Story(html=html, user_css="""
        body { font-family: sans-serif; font-size: 11pt; color: #142640; }
        h1 { font-size: 28pt; color: #152d49; }
        h2 { font-size: 17pt; color: #09695f; }
        p { margin: 7pt 0; }
        .caption { font-size: 10pt; color: #466078; }
        .score { font-size: 20pt; color: #09695f; }
    """)
    writer = pymupdf.DocumentWriter(output)
    try:
        more = True
        while more:
            device = writer.begin_page(page)
            more, filled = story.place(content)
            story.draw(device)
            writer.end_page()
            if more and filled[3] <= content.y0:
                raise ValueError("Practice report layout could not advance.")
    finally:
        writer.close()
    output.seek(0)
    return output
