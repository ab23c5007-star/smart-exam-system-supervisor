from django.db import models
from django.contrib.auth.models import User


class Profile(models.Model):

    ROLE_CHOICES = [
        ('teacher', 'Teacher'),
        ('student', 'Student'),
    ]

    user = models.OneToOneField(User, on_delete=models.CASCADE)

    role = models.CharField(
        max_length=10,
        choices=ROLE_CHOICES
    )

    def __str__(self):
        return self.user.username

class CourseMaterial(models.Model):

    teacher = models.ForeignKey(
        User,
        on_delete=models.CASCADE
    )

    title = models.CharField(max_length=200)

    practice_students = models.ManyToManyField(User, blank=True, related_name="practice_chapters")

    file = models.FileField(
        upload_to='course_materials/'
    )

    uploaded_at = models.DateTimeField(
        auto_now_add=True
    )

    def __str__(self):
        return self.title


class ExamPrintSettings(models.Model):
    material = models.OneToOneField(
        CourseMaterial, on_delete=models.CASCADE, related_name="exam_print_settings"
    )
    institution = models.CharField(max_length=120, default="University of Anbar")
    department = models.CharField(max_length=120, default="Department of Artificial Intelligence")
    subject = models.CharField(max_length=120)
    instructor = models.CharField(max_length=120)
    exam_date = models.DateField()
    duration_minutes = models.PositiveSmallIntegerField()
    total_marks = models.DecimalField(max_digits=6, decimal_places=2)


class SavedQuestionDraft(models.Model):
    class Status(models.TextChoices):
        DRAFT = "draft", "Draft"
        APPROVED = "approved", "Approved"
        EXCLUDED = "excluded", "Excluded"

    class Kind(models.TextChoices):
        MCQ = "mcq", "Multiple choice"
        TRUE_FALSE = "true_false", "True / False"
        ESSAY = "essay", "Short answer"

    status = models.CharField(max_length=8, choices=Status.choices, default=Status.DRAFT)
    kind = models.CharField(max_length=10, choices=Kind.choices, default=Kind.ESSAY)
    options = models.JSONField(default=list, blank=True)
    correction = models.TextField(blank=True, default="")
    exam_marks = models.DecimalField(max_digits=6, decimal_places=2, null=True, blank=True)
    shared_for_practice = models.BooleanField(default=False)

    @property
    def answer_key(self):
        return next((letter for letter, value in zip("ABCD", self.options) if value == self.answer), "")
    material = models.ForeignKey(
        CourseMaterial, on_delete=models.CASCADE, related_name="saved_question_drafts"
    )
    question = models.TextField()
    answer = models.TextField()
    source_excerpt = models.TextField()
    fingerprint = models.CharField(max_length=64, editable=False)
    saved_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-saved_at", "-pk"]
        constraints = [
            models.UniqueConstraint(
                fields=["material", "fingerprint"], name="unique_material_question_draft"
            )
        ]
