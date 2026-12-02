from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize VADER
analyzer = SentimentIntensityAnalyzer()


def analyze_sentiment(text):
    """
    Analyze financial news or stock-related text.
    Returns sentiment score and category.
    """

    scores = analyzer.polarity_scores(text)

    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return {
        "sentiment": sentiment,
        "compound_score": compound,
        "positive": scores["pos"],
        "negative": scores["neg"],
        "neutral": scores["neu"]
    }