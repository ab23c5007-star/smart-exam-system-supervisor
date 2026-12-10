from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("accounts", "0007_savedquestiondraft_exam_marks")]

    operations = [
        migrations.AddField(
            model_name="savedquestiondraft",
            name="shared_for_practice",
            field=models.BooleanField(default=False),
        ),
    ]
