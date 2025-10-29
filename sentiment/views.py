from rest_framework.response import Response
from rest_framework.decorators import api_view
from transformers import pipeline

sentiment_pipeline = pipeline("sentiment-analysis")

@api_view(["POST"])
def analyze_sentiment(request):
    texts = request.data.get("texts", None)
    if not texts or not isinstance(texts, list):
        return Response({"error": "Provide a list of texts"}, status=400)
    if any(not text.strip() for text in texts if isinstance(text, str)):
        return Response({"error": "Text inputs cannot be empty"}, status=400)
    results = sentiment_pipeline(texts)
    response_data = [
        {"text": text, "sentiment": result["label"], "score": result["score"]}
        for text, result in zip(texts, results)
    ]
    return Response(response_data)
