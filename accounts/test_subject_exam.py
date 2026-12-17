from decimal import Decimal

from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse

from .models import CourseMaterial, Profile, SavedQuestionDraft, Subject, SubjectExamSettings, SubjectExamSubmission
from .views import _SUBJECT_DRAFT_SALT
from django.core import signing


class SubjectExamTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.teacher = User.objects.create_user("teacher_exam", first_name="Dr Sam")
        cls.student = User.objects.create_user("student_exam", password="studentPassword-123")
        cls.other_teacher = User.objects.create_user("other_teacher")
        for user, role in ((cls.teacher, "teacher"), (cls.student, "student"), (cls.other_teacher, "teacher")):
            Profile.objects.create(user=user, role=role)
        cls.subject = Subject.objects.create(teacher=cls.teacher, title="Operating Systems")
        cls.first = CourseMaterial.objects.create(teacher=cls.teacher, subject=cls.subject, title="Chapter One", file="one.pdf")
        cls.second = CourseMaterial.objects.create(teacher=cls.teacher, subject=cls.subject, title="Chapter Two", file="two.pdf")
        cls.mcq = SavedQuestionDraft.objects.create(material=cls.first, fingerprint="first", question="Which metric is measured?",
            kind="mcq", options=["Throughput", "Latency", "Memory", "Cost"], answer="Throughput",
            source_excerpt="Private source chapter excerpt", status="approved", exam_marks=Decimal("2"))
        cls.tf = SavedQuestionDraft.objects.create(material=cls.second, fingerprint="second", question="A hidden statement",
            kind="true_false", answer="True", status="approved", exam_marks=Decimal("1"))

    def setUp(self):
        self.client.force_login(self.teacher)
        self.review = reverse("teacher_subject", args=[self.subject.pk])+"?tool=review"

    def action(self, action):
        return reverse("subject_exam_setup", args=[self.subject.pk, action])

    def test_individual_selection_and_existing_review_actions(self):
        common = {"answer": "True", "kind": "true_false", "options": []}
        items = [
            (self.first, {**common, "question": "Selected question"}),
            (self.second, {**common, "question": "Unchecked question"}),
        ]
        tokens = [signing.dumps([self.teacher.pk, self.subject.pk, lecture.pk, item],
                    salt=_SUBJECT_DRAFT_SALT) for lecture, item in items]
        result = self.client.post(reverse("teacher_subject", args=[self.subject.pk]), {
            "action":"save", "draft_tokens":[tokens[0]],
        }, follow=True)
        self.assertContains(result, "Selected question")
        self.assertNotContains(result, "Unchecked question")
        self.assertContains(result, "Operating Systems")
        self.assertContains(result, "Exam Details")
        draft = SavedQuestionDraft.objects.get(question="Selected question")
        action = reverse("review_subject_question", args=[self.subject.pk, draft.pk])
        self.client.post(action, {"action":"exclude"}, follow=True)
        draft.refresh_from_db()
        self.assertEqual(draft.status, "excluded")
        self.tf.refresh_from_db()
        self.assertEqual(self.tf.status, "approved")

    def test_publish_access_export_and_submit(self):
        details = {"institution":"University", "department":"AI", "subject":"Operating Systems",
                   "instructor":"Dr Sam", "exam_date":"2027-01-05", "duration_minutes":"60", "total_marks":"2"}
        self.assertRedirects(self.client.post(self.action("details"), details), self.review+"#review-export")
        self.client.post(reverse("review_subject_question", args=[self.subject.pk, self.tf.pk]), {"action":"exclude"})
        self.client.post(self.action("marks"), {f"marks_{self.mcq.pk}": "2"})
        for version in ("questions", "answer-key"):
            file = self.client.get(reverse("subject_exam_export", args=[self.subject.pk, version]))
            self.assertEqual(file.status_code, 200)
            self.assertIn(".docx", file["Content-Disposition"])
        self.assertContains(self.client.post(self.action("publish"), {"class_code": "demo8427"}, follow=True), "Exam published")
        code = SubjectExamSettings.objects.get(course=self.subject).access_code
        self.assertEqual(code, "DEMO8427")
        self.client.force_login(self.other_teacher)
        self.assertEqual(self.client.post(self.action("close")).status_code, 404)
        self.client.logout()
        start = reverse("student_class_exam")
        login_page = self.client.get(start)
        self.assertEqual(login_page.status_code, 200)
        for name in ("username", "password", "class_code"):
            self.assertContains(login_page, f'name="{name}"')
        login = {"action": "open", "username":"student_exam", "password":"studentPassword-123"}
        self.assertContains(self.client.post(start, {**login, "class_code":"ZZZZZZZZZZ"}), "Invalid or closed")
        self.assertNotIn("_auth_user_id", self.client.session)
        response = self.client.post(start, {**login, "class_code":code}, follow=True)
        self.assertContains(response, "Which metric is measured?")
        self.assertNotContains(response, "A hidden statement")
        self.assertNotContains(response, "Private source chapter excerpt")
        self.assertNotContains(response, "Chapter One")
        self.assertNotContains(response, "View latest result")
        self.assertNotIn("answer", response.context["questions"][0])
        self.assertEqual(self.client.get(self.review).status_code, 403)
        payload = {"action":"submit", f"q_{self.mcq.pk}":"Throughput"}
        self.assertContains(self.client.post(start, payload, follow=True), "Exam submitted")
        self.client.post(start, payload)
        attempt = SubjectExamSubmission.objects.get()
        self.assertEqual(attempt.answers[str(self.mcq.pk)]["mark"], "2")
        self.assertContains(self.client.get(start), "Score: 2 / 2")
        pdf = reverse("student_class_exam_pdf", args=[attempt.pk])
        pdf_response = self.client.get(pdf)
        self.assertEqual(pdf_response["Content-Type"], "application/pdf")
        self.assertTrue(b"".join(pdf_response.streaming_content).startswith(b"%PDF"))
        stranger = User.objects.create_user("another_student")
        Profile.objects.create(user=stranger, role="student")
        self.client.force_login(stranger)
        self.assertEqual(self.client.get(pdf).status_code, 404)
        self.client.force_login(self.teacher)
        self.assertContains(self.client.get(reverse("subject_exam_submissions", args=[self.subject.pk])), "student_exam")
        self.client.post(self.action("close"))
        self.client.force_login(self.student)
        self.assertContains(self.client.post(start, {"action":"open","class_code":code}), "Invalid or closed")
        self.client.force_login(self.teacher)
        self.assertContains(self.client.post(self.action("publish"), follow=True), "Exam published")
        self.client.force_login(self.student)
        self.assertContains(self.client.post(start, {"action":"open","class_code":code}, follow=True), "Which metric is measured?")
        response = self.client.post(start, {"action":"submit", f"q_{self.mcq.pk}":"Latency"}, follow=True)
        self.assertContains(response, "Exam submitted")
        self.assertContains(response, "Score: 0 / 2")
        self.assertContains(response, "Question 1: Incorrect")
        self.assertContains(response, "Review chapter: Chapter One")
        self.assertContains(response, "Correct answer:</strong> Throughput")
        latest = SubjectExamSubmission.objects.latest("pk")
        file = self.client.get(reverse("student_class_exam_pdf", args=[latest.pk]))
        import pymupdf
        with pymupdf.open(stream=b"".join(file.streaming_content), filetype="pdf") as report:
            text = " ".join(page.get_text() for page in report)
            self.assertIn("Question 1: Incorrect", text)
            self.assertIn("Correct answer: Throughput", text)
        self.assertEqual(SubjectExamSubmission.objects.count(), 2)
