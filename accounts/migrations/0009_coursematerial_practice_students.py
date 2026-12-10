from django.conf import settings
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("accounts", "0008_savedquestiondraft_shared_for_practice"),
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]
    operations = [
        migrations.AddField(
            model_name="coursematerial",
            name="practice_students",
            field=models.ManyToManyField(blank=True, related_name="practice_chapters", to=settings.AUTH_USER_MODEL),
        ),
    ]
