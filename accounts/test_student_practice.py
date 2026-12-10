from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse

from .models import CourseMaterial, Profile, SavedQuestionDraft
from .views import _draft_fingerprint


class StudentPracticeTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.teacher = User.objects.create_user(username="practice_teacher", password="test-teacher-password")
        cls.other = User.objects.create_user(username="practice_other")
        cls.student = User.objects.create_user(username="practice_student", password="test-student-password")
        for user, role in ((cls.teacher, "teacher"), (cls.other, "teacher"), (cls.student, "student")):
            Profile.objects.create(user=user, role=role)
        cls.chapter = CourseMaterial.objects.create(teacher=cls.teacher, title="Demo Chapter", file="demo.pdf")
        cls.chapter.practice_students.add(cls.student)
        cls.private = CourseMaterial.objects.create(teacher=cls.teacher, title="Private Chapter", file="private.pdf")

        def question(kind, prompt, answer, *, options=(), status="approved", material=cls.chapter):
            return SavedQuestionDraft.objects.create(
                material=material, kind=kind, question=prompt, answer=answer, options=list(options),
                status=status, fingerprint=_draft_fingerprint(prompt, answer, kind),
            )

        cls.mcq = question("mcq", "Pick the correct option.", "Choice B", options=["Choice A", "Choice B", "Choice C", "Choice D"])
        cls.tf = question("true_false", "Test true/false statement.", "False")
        cls.short = question("essay", "Explain the idea.", "Private model answer for the short response.")
        cls.private_question = question("essay", "Teacher-only exam prompt.", "Do not disclose.")
        cls.unapproved = question("essay", "Unapproved question.", "Draft answer.", status="draft")
        cls.private_chapter_question = question("essay", "Separate private chapter prompt.", "Private.", material=cls.private)

    def _review_action(self, q, action, client=None):
        return (client or self.client).post(reverse("review_question", args=[q.material_id, q.pk]), {"action": action})

    def test_student_login_needs_only_username_and_password(self):
        url = reverse("student_login")
        self.assertContains(self.client.get(url), "No exam code is needed")
        self.assertContains(self.client.post(url, {"username": self.student.username, "password": "incorrect"}), "Invalid username or password")
        self.assertContains(self.client.post(url, {"username": self.teacher.username, "password": "test-teacher-password"}), "not a student account")
        page = self.client.post(url, {"username": self.student.username, "password": "test-student-password"}, follow=True)
        self.assertContains(page, "Practice by chapter")
        self.assertContains(page, "No chapters shared yet")
        self.assertEqual(self.client.get(reverse("student_logout")).status_code, 405)
        self.assertRedirects(self.client.post(reverse("student_logout")), url, fetch_redirect_response=False)

    def test_only_shared_approved_prompts_and_feedback_after_answering(self):
        self.client.force_login(self.teacher)
        for q in (self.mcq, self.tf, self.short):
            self.assertEqual(self._review_action(q, "share_practice").status_code, 302)
        self._review_action(self.unapproved, "share_practice")
        self.unapproved.refresh_from_db()
        self.assertFalse(self.unapproved.shared_for_practice)

        self.client.force_login(self.student)
        page = self.client.get(reverse("student_dashboard"))
        self.assertContains(page, self.chapter.title)
        self.assertContains(page, "3 questions")
        self.assertNotContains(page, self.private.title)
        self.assertEqual(self.client.get(reverse("student_practice", args=[self.private.pk])).status_code, 404)
        self.assertEqual(self._review_action(self.private_question, "share_practice").status_code, 403)

        url = reverse("student_practice", args=[self.chapter.pk])
        initial = self.client.get(url)
        for q in (self.mcq, self.tf, self.short):
            self.assertContains(initial, q.question)
        for text in (self.short.answer, self.unapproved.question, self.private_question.question, "Correct answer:"):
            self.assertNotContains(initial, text)
        token = initial.context["form"]["snapshot"].value()
        answers = {"snapshot": token, f"answer_{self.mcq.pk}": "1", f"answer_{self.tf.pk}": "0",
                   f"answer_{self.short.pk}": "My answer."}
        invalid = self.client.post(url, dict(answers, snapshot="wrong"))
        self.assertContains(invalid, "The shared questions changed.")
        self.assertNotContains(invalid, self.short.answer)
        result = self.client.post(url, answers)
        self.assertContains(result, "1 of 2 correct.")
        self.assertContains(result, "Result summary")
        self.assertContains(result, "<dt>Incorrect answers</dt><dd>1</dd>", html=True)
        self.assertContains(result, 'href="#answer-review-2"')
        self.assertContains(result, 'id="answer-review-2"')
        self.assertNotContains(result, 'href="#answer-review-1"')
        self.assertNotContains(result, 'href="#answer-review-3"')
        self.assertContains(result, "<dt>Short answers for self-review</dt><dd>1</dd>", html=True)
        all_correct = self.client.post(url, dict(answers, **{f"answer_{self.tf.pk}": "1"}))
        self.assertContains(all_correct, "2 of 2 correct.")
        self.assertContains(all_correct, "All automatically checked answers are correct.")
        self.assertNotContains(all_correct, 'aria-label="Go to incorrect answers"')
        self.assertContains(result, self.short.answer)
        self.assertContains(result, "Review chapter: Demo Chapter.")
        self.assertIn("no-store", result.headers["Cache-Control"])

        self.client.force_login(self.teacher)
        self._review_action(self.mcq, "exclude")
        self.mcq.refresh_from_db()
        self.assertFalse(self.mcq.shared_for_practice)
        self.client.force_login(self.student)
        self.assertNotContains(self.client.get(url), self.mcq.question)
        self.assertNotContains(self.client.post(url, answers), self.short.answer)

    def test_wrong_answer_references_the_exact_pdf_page(self):
        from tempfile import TemporaryDirectory
        from django.core.files.uploadedfile import SimpleUploadedFile
        import pymupdf

        SavedQuestionDraft.objects.filter(pk=self.tf.pk).update(
            shared_for_practice=True, correction="The source gives a concrete correction.",
        )
        with TemporaryDirectory() as temp, self.settings(MEDIA_ROOT=temp):
            with pymupdf.open() as pdf:
                pdf.new_page().insert_text((45, 70), "Introductory page.")
                pdf.new_page().insert_text((45, 70), "The source gives a concrete correction.")
                content = pdf.tobytes()
            self.chapter.file = SimpleUploadedFile("references.pdf", content)
            self.chapter.save(update_fields=["file"])
            self.client.force_login(self.student)
            url = reverse("student_practice", args=[self.chapter.pk])
            before = self.client.get(url)
            self.assertNotContains(before, "PDF page 2")
            token = before.context["form"]["snapshot"].value()
            wrong = self.client.post(url, {"snapshot": token, f"answer_{self.tf.pk}": "0"})
            self.assertContains(wrong, "Review chapter: Demo Chapter.")
            self.assertContains(wrong, "PDF page 2")
            self.assertNotContains(wrong, "PDF page 1")
            correct = self.client.post(url, {"snapshot": token, f"answer_{self.tf.pk}": "1"})
            self.assertNotContains(correct, "Review chapter:")

    def test_slide_word_and_ambiguous_reference(self):
        from .practice_references import PracticeReferences

        pages = {"pages": [{"page": 2, "text": "Private model answer for the short response."}]}
        self.assertEqual(PracticeReferences(pages, ".pptx").locate(self.short), "Slide 2")
        pages["pages"].append({"page": 3, "text": "Private model answer for the short response."})
        self.assertEqual(PracticeReferences(pages, ".pdf").locate(self.short), "")
        word = {
            "pages": pages["pages"],
            "source_locations": [
                {"label": "Word paragraph 7", "text": "Private model answer for the short response."},
            ],
        }
        self.assertEqual(PracticeReferences(word, ".docx").locate(self.short), "Word paragraph 7")

    def test_chapter_access_and_pdf_are_limited_to_the_right_student(self):
        import pymupdf
        from django.test import Client

        second_student = User.objects.create_user(username="practice_second_student")
        Profile.objects.create(user=second_student, role="student")
        self.client.force_login(self.teacher)
        for q in (self.mcq, self.tf, self.short):
            self._review_action(q, "share_practice")
        grant_url = reverse("update_practice_access", args=[self.chapter.pk])
        student_url = reverse("student_practice", args=[self.chapter.pk])
        dashboard_url = reverse("student_dashboard")
        other = Client()
        other.force_login(second_student)
        self.assertNotContains(other.get(dashboard_url), self.chapter.title)
        self.assertEqual(other.get(student_url).status_code, 404)
        self.assertEqual(other.post(grant_url, {"action": "add", "username": second_student.username}).status_code, 403)
        self.assertContains(
            self.client.post(grant_url, {"action": "add", "username": self.other.username}, follow=True),
            "Enter the exact username of an active student account.",
        )
        forbidden_teacher = Client()
        forbidden_teacher.force_login(self.other)
        self.assertEqual(forbidden_teacher.post(grant_url, {"action": "add", "username": second_student.username}).status_code, 404)
        self.assertContains(
            self.client.post(grant_url, {"action": "add", "username": second_student.username}, follow=True),
            "Practice access granted",
        )
        self.assertContains(other.get(dashboard_url), self.chapter.title)
        self.assertContains(other.get(student_url), self.mcq.question)

        owner_student = Client()
        owner_student.force_login(self.student)
        form = owner_student.get(student_url).context["form"]
        answers = {"snapshot": form["snapshot"].value(), f"answer_{self.mcq.pk}": "1",
                   f"answer_{self.tf.pk}": "0", f"answer_{self.short.pk}": "My answer."}
        result = owner_student.post(student_url, answers)
        self.assertContains(result, "Download Result (PDF)")
        pdf_url = reverse("download_student_practice_result", args=[self.chapter.pk, result.context["report_token"]])
        self.assertEqual(other.get(pdf_url).status_code, 404)
        self.assertEqual(self.client.get(pdf_url).status_code, 403)
        latest_url = reverse("latest_student_practice_result")
        latest = owner_student.get(latest_url)
        self.assertContains(latest, "1 of 2 correct")
        self.assertContains(latest, "Open PDF in browser")
        inline = owner_student.get(pdf_url + "?view=inline")
        self.assertEqual(inline.status_code, 200)
        self.assertIn("inline", inline.headers["Content-Disposition"])
        inline.close()
        self.assertContains(other.get(latest_url, follow=True), "There is no practice result in this login session yet.")
        response = owner_student.get(pdf_url)
        self.assertEqual(response.status_code, 200)
        self.assertIn("attachment", response.headers["Content-Disposition"])
        self.assertIn("no-store", response.headers["Cache-Control"])
        from unicodedata import normalize

        with pymupdf.open(stream=b"".join(response.streaming_content), filetype="pdf") as doc:
            pdf_text = " ".join(normalize("NFKC", doc[0].get_text()).split())
        for value in (self.student.username, self.chapter.title, "1 of 2 correct", "Not an official exam grade"):
            self.assertIn(value, pdf_text)
        self.assertNotIn(self.short.answer, pdf_text)

        self.assertContains(
            self.client.post(grant_url, {"action": "remove", "student_id": self.student.pk}, follow=True),
            "Practice access removed",
        )
        self.assertEqual(owner_student.get(student_url).status_code, 404)
        self.assertEqual(owner_student.get(pdf_url).status_code, 404)
        self.assertEqual(other.get(student_url).status_code, 200)

    def test_owner_only_and_edits_unshare_a_question(self):
        self.client.force_login(self.other)
        self.assertEqual(self._review_action(self.short, "share_practice").status_code, 404)
        self.assertEqual(self.client.get(reverse("student_practice", args=[self.chapter.pk])).status_code, 403)
        self.client.force_login(self.teacher)
        self._review_action(self.short, "share_practice")
        self._review_action(self.short, "unshare_practice")
        self.short.refresh_from_db()
        self.assertFalse(self.short.shared_for_practice)
        self._review_action(self.short, "share_practice")
        self.client.post(reverse("review_question", args=[self.chapter.pk, self.short.pk]), {
            "action": "edit", "question": "Reworded practice question.", "answer": "Updated answer.",
        })
        self.short.refresh_from_db()
        self.assertFalse(self.short.shared_for_practice)
        self.assertEqual(self.short.status, "draft")
