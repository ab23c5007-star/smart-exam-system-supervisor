"""Printable question and answer-key documents from the same approved set."""
import io
import json
import re
from decimal import Decimal

from django.utils.crypto import salted_hmac
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Mm, Pt, RGBColor

EXAM_QUESTION_SECTIONS = (
    ("mcq", "Multiple Choice"),
    ("true_false", "True / False"),
    ("essay", "Short Answer"),
)


def _word_text(value):
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", "", str(value))


def _exam_detail_lines(exam):
    return (
        ("Subject", exam.subject),
        ("Instructor", exam.instructor),
        ("Exam Date", exam.exam_date.strftime("%d %b %Y")),
        ("Duration", f"{exam.duration_minutes} minutes"),
        ("Total Marks", format_marks(exam.total_marks)),
    )


def _add_exam_header(doc, exam, title, include_answers):
    for value in (exam.institution, exam.department):
        line = doc.add_paragraph()
        line.alignment = WD_ALIGN_PARAGRAPH.CENTER
        line.add_run(_word_text(value)).bold = True
        line.paragraph_format.keep_with_next = True
    title_paragraph = doc.add_paragraph(title, style="Title")
    title_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for label, value in _exam_detail_lines(exam):
        line = doc.add_paragraph()
        line.add_run(f"{label}: ").bold = True
        line.add_run(_word_text(value))
        line.paragraph_format.space_after = Pt(4)
    if not include_answers:
        doc.add_paragraph("Student Name: __________________________________________")
        doc.add_paragraph("Student ID: ___________________     Section: _________________")


def format_marks(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def exam_question_groups(approved, *, include_empty=False):
    return [
        (title, questions, sum((q.exam_marks or Decimal("0") for q in questions), Decimal("0")))
        for kind, title in EXAM_QUESTION_SECTIONS
        if (questions := [q for q in approved if q.kind == kind]) or include_empty
    ]


def exam_marks_issue(approved, total_marks):
    if any(q.exam_marks is None or q.exam_marks <= 0 for q in approved):
        return "Enter and save marks for every approved question."
    assigned = sum((q.exam_marks for q in approved), Decimal("0"))
    if assigned != total_marks:
        return f"Saved marks add up to {format_marks(assigned)} but the exam total is {format_marks(total_marks)}. Adjust the marks before downloading."
    return ""


def build_review_docx(material, approved, exam, *, include_answers=False):
    ordered_groups = exam_question_groups(approved)
    doc = Document()
    title = "Teacher Copy: Questions and Answers" if include_answers else "Student Copy: Questions Only"
    doc.core_properties.title = title
    section = doc.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.top_margin = section.bottom_margin = Inches(1)
    section.left_margin = section.right_margin = Inches(1)
    for name, size in (("Normal", 12), ("Subtitle", 11), ("Title", 18), ("Heading 1", 15)):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
    style = doc.styles["Normal"]
    style.paragraph_format.line_spacing = 1.1
    style.paragraph_format.space_after = Pt(6)
    _add_exam_header(doc, exam, title, include_answers)
    snapshot = json.dumps([
        material.pk, exam.institution, exam.department, _exam_detail_lines(exam),
        [(q.pk, q.kind, q.question, q.options, q.answer, q.correction, format_marks(q.exam_marks)) for q in approved]
    ], ensure_ascii=True)
    reference = salted_hmac("accounts.export.approved-set", snapshot, algorithm="sha256").hexdigest()[:12].upper()
    doc.add_paragraph(f"Set: {reference}  |  {len(approved)} approved question(s)")
    number = 0
    for section_title, items, subtotal in ordered_groups:
        doc.add_heading(f"{section_title} ({format_marks(subtotal)} marks)", level=1)
        for question in items:
            number += 1
            prompt = doc.add_paragraph()
            prompt.add_run(f"{number}. ").bold = True
            prompt.add_run(_word_text(question.question))
            label = "mark" if question.exam_marks == 1 else "marks"
            prompt.add_run(f" [{format_marks(question.exam_marks)} {label}]").bold = True
            prompt.paragraph_format.keep_with_next = True
            if question.kind == "mcq":
                for index, (letter, option) in enumerate(zip("ABCD", question.options)):
                    paragraph = doc.add_paragraph(f"{letter}. {_word_text(option)}")
                    paragraph.paragraph_format.left_indent = Inches(.22)
                    paragraph.paragraph_format.keep_with_next = include_answers or index < len(question.options) - 1
            if include_answers:
                answer = _word_text(question.answer)
                if question.kind == "mcq" and question.answer_key:
                    answer = f"{question.answer_key}. {answer}"
                key = doc.add_paragraph(f"Answer: {answer}")
                if question.kind == "true_false" and question.correction:
                    key.paragraph_format.keep_with_next = True
                    doc.add_paragraph("Correction: " + _word_text(question.correction))
            elif question.kind == "true_false":
                doc.add_paragraph("True   /   False").paragraph_format.left_indent = Inches(.22)
            elif question.kind == "essay":
                first = doc.add_paragraph("_" * 55)
                first.paragraph_format.keep_with_next = True
                doc.add_paragraph("_" * 55)
    if include_answers:
        signature = doc.add_paragraph("Instructor Signature: ____________________________")
        signature.paragraph_format.space_before = Pt(18)
        signature.paragraph_format.keep_with_next = True
        doc.add_paragraph("Head of Department Approval: ____________________________")
    output = io.BytesIO()
    doc.save(output)
    output.seek(0)
    return output

