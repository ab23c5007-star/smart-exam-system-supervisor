from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("accounts", "0009_coursematerial_practice_students")]

    operations = [
        migrations.AddField(
            model_name="savedquestiondraft",
            name="origin",
            field=models.CharField(
                choices=[("legacy", "Earlier question"), ("semantic", "Semantic search"),
                         ("generated", "Question generator"), ("manual", "Manual entry")],
                default="legacy",
                max_length=10,
            ),
        ),
    ]
