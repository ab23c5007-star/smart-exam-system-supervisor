import io
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from .models import CourseMaterial, Profile, SavedQuestionDraft, Subject


class SubjectWorkflowTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.teacher = User.objects.create_user(username="subject_owner")
        cls.other = User.objects.create_user(username="other_subject_owner")
        Profile.objects.create(user=cls.teacher, role="teacher")
        Profile.objects.create(user=cls.other, role="teacher")
        cls.foreign_subject = Subject.objects.create(teacher=cls.other, title="Other teacher")
        cls.foreign_lecture = CourseMaterial.objects.create(
            teacher=cls.other, subject=cls.foreign_subject, file="private.pdf", title="Private lecture",
        )

    def setUp(self):
        self.client.force_login(self.teacher)

    def create_subject(self, title):
        return self.client.post(reverse("teacher_subjects"), {"title": title}).url

    def test_teacher_can_group_and_generate_across_three_file_formats(self):
        import chromadb
        import pymupdf
        from docx import Document
        from pptx import Presentation
        from pptx.util import Inches

        with pymupdf.open() as doc:
            doc.new_page().insert_text((40, 60), "BSBI: Blocked sort-based indexing")
            pdf = doc.tobytes()
        word = Document()
        word.add_paragraph("SPIMI: Single-pass in-memory indexing")
        word_data = io.BytesIO()
        word.save(word_data)
        slides = Presentation()
        slide = slides.slides.add_slide(slides.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1), Inches(1), Inches(8), Inches(3)).text = (
            "Earlybird: Real-time search at Twitter."
        )
        slides_data = io.BytesIO()
        slides.save(slides_data)

        self.assertContains(self.client.get(reverse("teacher_dashboard")), "My Subjects")
        url = self.create_subject("Information Retrieval")
        subject = Subject.objects.get(teacher=self.teacher)
        self.assertContains(self.client.get(url), "No chapters yet.")
        collection = chromadb.EphemeralClient().create_collection(name="subject_" + uuid4().hex)
        with TemporaryDirectory() as media, self.settings(MEDIA_ROOT=media), patch(
            "accounts.vector_store.collection", collection
        ):
            for filename, data in (("one.pdf", pdf), ("two.docx", word_data.getvalue()),
                                   ("three.pptx", slides_data.getvalue())):
                path = reverse("upload_material") if filename.endswith(".docx") else reverse(
                    "upload_subject_material", args=[subject.pk]
                )
                response = self.client.post(path, {
                    "title": filename, "file": SimpleUploadedFile(filename, data),
                })
                self.assertEqual(response.status_code, 302)
            existing = CourseMaterial.objects.get(title="two.docx")
            self.assertIsNone(existing.subject)
            self.client.post(url, {"action": "attach", "material": existing.pk})
            self.assertEqual(subject.lectures.count(), 3)
            payload = {"action": "generate", "selection": "all", "essay_count": 3}
            batch = self.client.post(url, payload)
            self.assertContains(batch, "3 of 3 requested new questions.")
            self.assertContains(batch, "Save selected drafts")
            rows = batch.context["result"]["groups"][0]["items"]
            self.assertEqual({row["lecture"].title for row in rows}, {"one.pdf", "two.docx", "three.pptx"})
            self.assertTrue(all(row["item"]["source_excerpt"] for row in rows))
            only = self.client.post(url, {**payload, "selection": "selected", "lectures": [existing.pk]})
            self.assertContains(only, "1 of 3 requested new questions.")
            self.assertEqual(only.context["result"]["groups"][0]["items"][0]["lecture"], existing)
            other_url = self.create_subject("Other subject")
            tokens = [row["token"] for row in rows]
            self.assertEqual(self.client.post(other_url, {"action": "save", "draft_tokens": tokens}).status_code, 403)
            self.assertFalse(SavedQuestionDraft.objects.exists())
            bad = self.client.post(url, {"action": "save", "draft_tokens": [tokens[0], "invalid"]}, follow=True)
            self.assertContains(bad, "could not be verified")
            self.assertFalse(SavedQuestionDraft.objects.exists())
            saved = self.client.post(url, {"action": "save", "draft_tokens": tokens}, follow=True)
            self.assertContains(saved, "Saved 3 draft(s) to their original lectures.")
            self.assertContains(self.client.get(reverse("review_questions", args=[existing.pk])), "SPIMI")
            repeated = self.client.post(url, payload)
            self.assertContains(repeated, "No new questions found.")
            self.assertContains(repeated, "Previously saved matches skipped: 3")
            self.assertEqual(SavedQuestionDraft.objects.count(), 3)

    def test_subject_and_lecture_ownership(self):
        url = self.create_subject("My subject")
        self.assertNotContains(self.client.get(reverse("teacher_subjects")), self.foreign_subject.title)
        self.assertEqual(self.client.get(reverse("teacher_subject", args=[self.foreign_subject.pk])).status_code, 404)
        self.assertEqual(self.client.get(reverse("upload_subject_material", args=[self.foreign_subject.pk])).status_code, 404)
        self.client.post(url, {"action": "attach", "material": self.foreign_lecture.pk})
        self.foreign_lecture.refresh_from_db()
        self.assertEqual(self.foreign_lecture.subject, self.foreign_subject)
        response = self.client.post(url, {
            "action": "generate", "selection": "selected", "essay_count": 1,
            "lectures": [self.foreign_lecture.pk],
        })
        self.assertContains(response, "Select valid lectures from this subject.")

    def test_subject_workspace_groups_chapters_and_searches_together(self):
        url = self.create_subject("Operating systems")
        subject = Subject.objects.get(teacher=self.teacher)
        first = CourseMaterial.objects.create(
            teacher=self.teacher, subject=subject, file="disk.pdf", title="Disk chapter",
        )
        second = CourseMaterial.objects.create(
            teacher=self.teacher, subject=subject, file="index.pdf", title="Index chapter",
        )
        CourseMaterial.objects.create(teacher=self.teacher, file="loose.pdf", title="Ungrouped chapter")
        dashboard = self.client.get(reverse("teacher_dashboard"))
        self.assertContains(dashboard, "Operating systems", count=1)
        self.assertContains(dashboard, "2 chapters")
        self.assertContains(dashboard, "Ungrouped chapter")
        self.assertNotContains(dashboard, "Disk chapter")
        self.assertNotContains(dashboard, "Index chapter")
        page = self.client.get(url)
        for label in ("Disk chapter", "Index chapter", "Semantic Search", "Review Questions"):
            self.assertContains(page, label)
        evidence = {first.pk: ["Disk seeks: No data is transferred while the disk head is being positioned."],
                    second.pk: ["BSBI: Blocked sort-based indexing."]}
        with patch("accounts.views.search_chunks", side_effect=lambda lecture, question: evidence[lecture.pk]) as search:
            response = self.client.post(url, {"action": "search", "question": "What is BSBI?"})
            self.assertEqual({call.args[0].pk for call in search.call_args_list}, {first.pk, second.pk})
            self.assertContains(response, 'aria-label="Supported answer"', count=1)
            self.assertContains(response, "Source chapter: Index chapter")
            result = response.context["search_result"]
            save_url = reverse("save_subject_search_draft", args=[subject.pk, second.pk])
            saved = self.client.post(save_url, {"draft_token": result["token"]}, follow=True)
            self.assertContains(saved, "Draft saved.")
            self.assertEqual(SavedQuestionDraft.objects.get().material, second)
            self.assertContains(saved, "Previously saved search questions (1)")
            self.assertNotContains(saved, "Previously saved generated questions")
            generated = self.client.get(url + "?tool=generate")
            self.assertContains(generated, "Short Answer (0)")
            self.assertNotContains(generated, "What is BSBI?")
            generated_draft = SavedQuestionDraft.objects.create(
                material=first, kind="essay", origin=SavedQuestionDraft.Origin.GENERATED,
                question="Generated-only sample", answer="Disk access", fingerprint="generated-only",
            )
            generation_panel = self.client.get(url + "?tool=generate")
            self.assertContains(generation_panel, generated_draft.question)
            self.assertContains(generation_panel, "Short Answer (1)")
            self.assertNotContains(generation_panel, "What is BSBI?")
            self.assertNotContains(self.client.get(url + "?tool=search"), generated_draft.question)
            review_panel = self.client.get(url + "?tool=review")
            self.assertContains(review_panel, generated_draft.question)
            self.assertContains(review_panel, "What is BSBI?")
            self.assertContains(saved, "Source chapter: Index chapter")
            limited = self.client.post(url, {"action": "search", "question": "What is BSBI?",
                                            "search_chapter": first.pk})
            self.assertContains(limited, "No supported answer found")
            invalid = self.client.post(url, {"action": "search", "question": "What is BSBI?",
                                            "search_chapter": self.foreign_lecture.pk})
            self.assertContains(invalid, "choose a chapter in this subject")
            wrong = reverse("save_subject_search_draft", args=[subject.pk, first.pk])
            self.assertEqual(self.client.post(wrong, {"draft_token": result["token"]}).status_code, 403)

    def test_subject_search_falls_back_to_source_when_ranking_misses_definition(self):
        url = self.create_subject("Definitions")
        subject = Subject.objects.get(teacher=self.teacher)
        chapter = CourseMaterial.objects.create(
            teacher=self.teacher, subject=subject, file="criteria.pdf", title="Scheduling criteria",
        )
        text = (
            "Scheduling metrics\n\n"
            "\u2022 Throughput: the number of processes that complete their execution per time unit.\n\n"
            "An operating system (OS) is a program that manages the computer hardware."
        )
        with patch("accounts.views.search_chunks", return_value=["Throughput appears among the criteria."]), \
             patch("accounts.views.read_course_file", return_value={"text": text, "pages": [{"text": text}]}):
            for question, expected in [
                ("What is throughput?", "the number of processes that complete their execution per time unit."),
                ("What is an operating system?", "a program that manages the computer hardware."),
            ]:
                with self.subTest(question=question):
                    response = self.client.post(url, {"action": "search", "question": question})
                    self.assertContains(response, 'aria-label="Supported answer"', count=1)
                    self.assertEqual(response.context["search_result"]["answer"], expected)
                    self.assertEqual(response.context["search_result"]["lecture"], chapter)
            other = self.client.post(url, {"action": "search", "question": "When was the operating system made?"})
            self.assertContains(other, "No supported answer found")
