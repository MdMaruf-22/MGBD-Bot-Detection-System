from rest_framework import serializers


class PredictRequestSerializer(serializers.Serializer):
    username = serializers.CharField(
        required=True,
        allow_blank=False,
        max_length=15,  # X usernames are capped at 15 chars
        trim_whitespace=True,
    )

    def validate_username(self, value):
        cleaned = value.lstrip("@").strip()
        if not cleaned:
            raise serializers.ValidationError("Username cannot be empty.")
        if not cleaned.replace("_", "").isalnum():
            raise serializers.ValidationError(
                "Username may only contain letters, numbers, and underscores."
            )
        return cleaned


class PredictResponseSerializer(serializers.Serializer):
    username = serializers.CharField()
    predicted_label = serializers.CharField()
    bot_probability = serializers.FloatField()
    human_probability = serializers.FloatField()
    cached = serializers.BooleanField()