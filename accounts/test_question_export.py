
from datetime import date
from decimal import Decimal
from io import BytesIO

from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse
from docx import Document

from .models import CourseMaterial, ExamPrintSettings, Profile, SavedQuestionDraft
from .views import _draft_fingerprint


class QuestionExportTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.teacher = User.objects.create_user(username="export_teacher")
        cls.other = User.objects.create_user(username="other_export_teacher")
        cls.student = User.objects.create_user(username="export_student")
        for user, role in ((cls.teacher, "teacher"), (cls.other, "teacher"), (cls.student, "student")):
            Profile.objects.create(user=user, role=role)
        cls.material = CourseMaterial.objects.create(teacher=cls.teacher, title="IR Lecture 2", file="ir.pptx")
        cls.empty = CourseMaterial.objects.create(teacher=cls.teacher, title="Empty", file="empty.pdf")
        cls.details = ExamPrintSettings.objects.create(
            material=cls.material, institution="University of Anbar", department="Department of Artificial Intelligence",
            subject="Information Retrieval", instructor="Dr. Test Instructor", exam_date=date(2027, 1, 12),
            duration_minutes=90, total_marks=Decimal("30"),
        )
        specs = (
            (cls.material, "essay", "Describe the role of the master machine.", "Assigns tasks to idle machines.", [], "", "approved"),
            (cls.material, "mcq", "What does BSBI stand for?", "Blocked sort-based indexing",
             ["Balanced sort-based indexing", "Blocked sort-based indexing", "Buffered sort-based indexing", "Batched sort-based indexing"],
             "", "approved"),
            (cls.material, "true_false", "A disk seek transfers data while the disk head moves.", "False", [],
             "No data is transferred during a disk seek.", "approved"),
            (cls.material, "essay", "Do not include this excluded question.", "Excluded answer.", [], "", "excluded"),
            (cls.material, "essay", "Do not include this draft question.", "Draft answer.", [], "", "draft"),
            (cls.empty, "essay", "Do not include this other lecture draft.", "Other answer.", [], "", "draft"),
        )
        for material, kind, prompt, answer, options, correction, status in specs:
            SavedQuestionDraft.objects.create(
                material=material, kind=kind, question=prompt, answer=answer, status=status,
                options=options, correction=correction, source_excerpt="Teacher's full source excerpt",
                exam_marks=Decimal("10") if status == "approved" else None,
                fingerprint=_draft_fingerprint(prompt, answer, kind),
            )

    def setUp(self):
        self.client.force_login(self.teacher)

    def _url(self, version, material=None):
        return reverse("export_review_docx", args=[(material or self.material).pk, version])

    def _document_text(self, version):
        response = self.client.get(self._url(version))
        self.assertEqual(response.status_code, 200)
        suffix = "teacher-copy-with-answers" if version == "answer-key" else "student-copy-questions-only"
        self.assertIn(f"-{suffix}.docx", response.headers["Content-Disposition"])
        self.assertIn("no-store", response.headers["Cache-Control"])
        doc = Document(BytesIO(b"".join(response.streaming_content)))
        return [p.text for p in doc.paragraphs]

    def test_downloads_share_numbering_but_hide_key_from_questions(self):
        questions, answers = self._document_text("questions"), self._document_text("answer-key")
        self.assertEqual([p for p in questions if p.startswith("Set:")], [p for p in answers if p.startswith("Set:")])
        for number, prompt in enumerate((
            "What does BSBI stand for?",
            "A disk seek transfers data while the disk head moves.",
            "Describe the role of the master machine.",
        ), 1):
            self.assertIn(f"{number}. {prompt} [10 marks]", questions)
            self.assertIn(f"{number}. {prompt} [10 marks]", answers)
        for group in ("Multiple Choice", "True / False", "Short Answer"):
            self.assertIn(f"{group} (10 marks)", questions)
            self.assertIn(f"{group} (10 marks)", answers)
        self.assertIn("B. Blocked sort-based indexing", questions)
        self.assertIn("Student Copy: Questions Only", questions)
        self.assertIn("Teacher Copy: Questions and Answers", answers)
        for lines in (questions, answers):
            for expected in (
                "University of Anbar", "Department of Artificial Intelligence",
                "Subject: Information Retrieval", "Instructor: Dr. Test Instructor",
                "Exam Date: 12 Jan 2027", "Duration: 90 minutes", "Total Marks: 30",
            ):
                self.assertIn(expected, lines)
            self.assertNotIn("IR Lecture 2", lines)
        self.assertTrue(any(p.startswith("Student Name:") for p in questions))
        self.assertTrue(any(p.startswith("Student ID:") for p in questions))
        self.assertFalse(any(p.startswith("Student Name:") for p in answers))
        self.assertTrue(any(p.startswith("Head of Department Approval:") for p in answers))
        self.assertFalse(any(p.startswith("Head of Department Approval:") for p in questions))
        self.assertIn("A. Balanced sort-based indexing", answers)
        self.assertIn("Answer: B. Blocked sort-based indexing", answers)
        self.assertIn("Answer: False", answers)
        self.assertIn("Correction: No data is transferred during a disk seek.", answers)
        self.assertIn("Answer: Assigns tasks to idle machines.", answers)
        self.assertNotIn("Answer:", "\n".join(questions))
        self.assertNotIn("Correction:", "\n".join(questions))
        self.assertNotIn("Assigns tasks to idle machines.", questions)
        for lines in (questions, answers):
            self.assertNotIn("Do not include", "\n".join(lines))
            self.assertNotIn("Teacher's full source excerpt", "\n".join(lines))

    def test_review_buttons_and_no_approved_questions(self):
        review = self.client.get(reverse("review_questions", args=[self.material.pk]))
        self.assertContains(review, "Student Copy: Questions Only (.docx)")
        self.assertContains(review, "Teacher Copy: Questions &amp; Answers (.docx)")
        self.assertNotContains(self.client.get(reverse("review_questions", args=[self.empty.pk])), "Student Copy: Questions Only (.docx)")
        response = self.client.get(self._url("questions", material=self.empty), follow=True)
        self.assertContains(response, "Approve at least one question before exporting.")
        self.assertEqual(self.client.get(self._url("bogus")).status_code, 404)

    def test_exam_details_are_required_and_saved_for_both_downloads(self):
        self.details.delete()
        response = self.client.get(self._url("questions"), follow=True)
        self.assertContains(response, "Save the exam details before downloading")
        self.assertNotContains(response, "Student Copy: Questions Only (.docx)")
        url = reverse("save_exam_print_settings", args=[self.material.pk])
        payload = {
            "institution": "University of Anbar", "department": "Department of Artificial Intelligence",
            "subject": "Applied IR", "instructor": "Dr. New Instructor",
            "exam_date": "2027-01-20", "duration_minutes": 120, "total_marks": "30.50",
        }
        invalid = self.client.post(url, dict(payload, duration_minutes=0))
        self.assertContains(invalid, "Ensure this value is greater than or equal to 1.")
        self.assertFalse(ExamPrintSettings.objects.filter(material=self.material).exists())
        response = self.client.post(url, payload, follow=True)
        self.assertContains(response, "Exam details saved.")
        self.assertEqual(ExamPrintSettings.objects.get(material=self.material).total_marks, Decimal("30.50"))
        paper = self.client.get(self._url("questions"), follow=True)
        self.assertContains(paper, "Saved marks add up to 30 but the exam total is 30.5")
        marks_url = reverse("save_exam_marks", args=[self.material.pk])
        questions = list(self.material.saved_question_drafts.filter(status="approved").order_by("pk"))
        data = {f"marks_{q.pk}": "10" for q in questions}
        data[f"marks_{questions[0].pk}"] = "10.50"
        self.assertContains(self.client.post(marks_url, data, follow=True), "The total matches the exam details.")
        questions[0].refresh_from_db()
        self.assertEqual(questions[0].exam_marks, Decimal("10.50"))
        for version in ("questions", "answer-key"):
            lines = self._document_text(version)
            self.assertIn("Subject: Applied IR", lines)
            self.assertIn("Duration: 120 minutes", lines)
            self.assertIn("Total Marks: 30.5", lines)
        self.client.force_login(self.other)
        self.assertEqual(self.client.post(url, payload).status_code, 404)
        self.client.force_login(self.student)
        self.assertEqual(self.client.post(url, payload).status_code, 403)

    def test_marks_may_be_saved_in_progress_but_export_requires_all(self):
        marks_url = reverse("save_exam_marks", args=[self.material.pk])
        rows = list(self.material.saved_question_drafts.filter(status="approved").order_by("pk"))
        data = {f"marks_{q.pk}": "10" for q in rows}
        data[f"marks_{rows[0].pk}"] = ""
        response = self.client.post(marks_url, data, follow=True)
        self.assertContains(response, "Enter and save marks for every approved question.")
        self.assertNotContains(response, "Student Copy: Questions Only (.docx)")
        self.assertContains(self.client.get(self._url("questions"), follow=True), "Enter and save marks for every approved question.")
        invalid = dict(data)
        invalid[f"marks_{rows[0].pk}"] = "-1"
        self.assertContains(self.client.post(marks_url, invalid), "Ensure this value is greater than or equal to 0.01.")
        excluded = self.material.saved_question_drafts.get(status="excluded")
        self.assertContains(self.client.post(marks_url, dict(data, **{f"marks_{excluded.pk}": "5"})), "The approved set changed.")
        excluded.refresh_from_db()
        self.assertIsNone(excluded.exam_marks)
        self.client.force_login(self.other)
        self.assertEqual(self.client.post(marks_url, data).status_code, 404)

    def test_missing_types_can_be_added_then_marked_to_reach_100(self):
        self.details.total_marks = Decimal("100")
        self.details.save(update_fields=["total_marks"])
        saved = self.material.saved_question_drafts
        saved.filter(kind__in=("mcq", "true_false")).update(status="excluded", exam_marks=None)
        short = saved.get(kind="essay", status="approved")
        short.exam_marks = Decimal("40")
        short.save(update_fields=["exam_marks"])
        review_url = reverse("review_questions", args=[self.material.pk])
        marks_url = reverse("save_exam_marks", args=[self.material.pk])
        page = self.client.get(review_url)
        self.assertContains(page, "Marks remaining: 60")
        self.assertContains(page, "No approved Multiple Choice questions")
        self.assertContains(page, "No approved True / False questions")
        self.assertNotContains(page, "Student Copy: Questions Only (.docx)")

        payloads = {
            "mcq": {"question": "Which option is correct?", "answer": "B", "option_A": "First",
                    "option_B": "Second", "option_C": "Third", "option_D": "Fourth"},
            "true_false": {"question": "Is the example statement accurate?", "answer": "False",
                           "correction": "The source says otherwise."},
        }
        for kind, payload in payloads.items():
            add_url = reverse("add_manual_question", args=[self.material.pk, kind])
            self.assertContains(self.client.get(add_url), "Save as Draft")
            if kind == "mcq":
                self.assertContains(
                    self.client.post(add_url, dict(payload, option_D="First")), "Enter four different options",
                )
            self.assertContains(self.client.post(add_url, payload, follow=True), "Approve it to add a marks field.")
            draft = saved.get(question=payload["question"])
            self.assertEqual(draft.status, "draft")
            self.assertContains(self.client.post(add_url, payload, follow=True), "already saved")
            self.assertNotContains(self.client.get(review_url), f'name="marks_{draft.pk}"')
            approve_url = reverse("review_question", args=[self.material.pk, draft.pk])
            self.assertContains(
                self.client.post(approve_url, {"action": "approve"}, follow=True), f'name="marks_{draft.pk}"',
            )
        marks = {f"marks_{q.pk}": ("40" if q == short else "30") for q in saved.filter(status="approved")}
        page = self.client.post(marks_url, marks, follow=True)
        self.assertContains(page, "Marks saved: 100 / 100")
        self.assertContains(page, "Student Copy: Questions Only (.docx)")
        self.assertIn("Total Marks: 100", self._document_text("questions"))
        mcq_url = reverse("add_manual_question", args=[self.material.pk, "mcq"])
        self.client.force_login(self.other)
        self.assertEqual(self.client.post(mcq_url, payloads["mcq"]).status_code, 404)
        self.client.force_login(self.student)
        self.assertEqual(self.client.post(mcq_url, payloads["mcq"]).status_code, 403)

    def test_only_lesson_owner_can_download(self):
        self.client.force_login(self.other)
        self.assertEqual(self.client.get(self._url("answer-key")).status_code, 404)
        self.client.force_login(self.student)
        self.assertEqual(self.client.get(self._url("questions")).status_code, 403)
        self.client.logout()
        self.assertEqual(self.client.get(self._url("answer-key")).status_code, 302)

