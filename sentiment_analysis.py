
# =====================================================
# CODEALPHA TASK 4 - SENTIMENT ANALYSIS
# Project: Sentiment Analysis Using Python and NLP
# =====================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import json

from pathlib import Path
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud, STOPWORDS

# =====================================================
# 1. PROJECT SETUP
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "output"
CHART_DIR = OUTPUT_DIR / "charts"

OUTPUT_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

analyzer = SentimentIntensityAnalyzer()

print("=" * 60)
print("CODEALPHA TASK 4 - SENTIMENT ANALYSIS")
print("=" * 60)


# =====================================================
# 2. CREATE SAMPLE DATASET AUTOMATICALLY
# =====================================================

reviews_data = {
    "review_id": range(1, 21),

    "source": [
        "Amazon", "Amazon", "Amazon", "Social Media",
        "Social Media", "News", "Amazon", "Social Media",
        "News", "Amazon", "Amazon", "News",
        "Social Media", "Amazon", "News", "Amazon",
        "Social Media", "Amazon", "News", "Social Media"
    ],

    "review": [
        "This book is wonderful and amazing. I really love it.",
        "The book is boring and disappointing. Very bad experience.",
        "Excellent story with beautiful writing. Highly recommended.",
        "I absolutely love this product. It is fantastic!",
        "Worst experience ever. I am very unhappy.",
        "The report provides useful and balanced information.",
        "Amazing book with excellent content and great examples.",
        "This service is terrible and very disappointing.",
        "The announcement was published yesterday.",
        "I enjoyed reading this wonderful and interesting book.",
        "Poor quality and bad writing. I do not recommend it.",
        "The news contains information about the latest update.",
        "Fantastic work! I am very happy with the result.",
        "Not worth the money. Very poor quality.",
        "The article explains the topic in a simple way.",
        "Brilliant book. I really enjoyed every chapter.",
        "I hate this experience. It was frustrating and awful.",
        "The story is okay, but some chapters are too long.",
        "The report was released on Monday.",
        "Excellent service and a wonderful experience!"
    ]
}

# Save dataset automatically
df = pd.DataFrame(reviews_data)

df.to_csv(
    BASE_DIR / "reviews.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDataset created successfully!")

print("\nFirst five records:")
print(df.head())


# =====================================================
# 3. TEXT PREPROCESSING
# =====================================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        "",
        text
    )

    text = re.sub(
        r"[^a-z\s']",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


df["cleaned_review"] = df["review"].apply(clean_text)

print("\nText preprocessing completed!")


# =====================================================
# 4. SENTIMENT ANALYSIS
# =====================================================

def classify_sentiment(score):

    if score >= 0.05:
        return "Positive"

    elif score <= -0.05:
        return "Negative"

    else:
        return "Neutral"


# Calculate sentiment scores

scores = df["review"].apply(
    analyzer.polarity_scores
)

df["positive_score"] = scores.apply(
    lambda x: x["pos"]
)

df["negative_score"] = scores.apply(
    lambda x: x["neg"]
)

df["neutral_score"] = scores.apply(
    lambda x: x["neu"]
)

df["compound_score"] = scores.apply(
    lambda x: x["compound"]
)

# Classify reviews

df["sentiment"] = df["compound_score"].apply(
    classify_sentiment
)

df["word_count"] = df["cleaned_review"].apply(
    lambda x: len(x.split())
)

print("\nSentiment analysis completed!")


# =====================================================
# 5. DISPLAY SENTIMENT RESULTS
# =====================================================

print("\nSENTIMENT ANALYSIS RESULTS")
print("-" * 60)

print(
    df[
        ["review", "compound_score", "sentiment"]
    ].to_string(index=False)
)

sentiment_counts = df["sentiment"].value_counts().reindex(
    ["Positive", "Neutral", "Negative"],
    fill_value=0
)

print("\nSentiment Counts:")

print(sentiment_counts)


# =====================================================
# 6. SENTIMENT DISTRIBUTION BAR CHART
# =====================================================

plt.figure(figsize=(9, 5))

sns.barplot(
    x=sentiment_counts.index,
    y=sentiment_counts.values
)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.savefig(
    CHART_DIR / "01_sentiment_distribution.png"
)

plt.show()


# =====================================================
# 7. SENTIMENT PIE CHART
# =====================================================

plt.figure(figsize=(7, 7))

plt.pie(
    sentiment_counts.values,
    labels=sentiment_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Sentiment Percentage")

plt.tight_layout()

plt.savefig(
    CHART_DIR / "02_sentiment_percentage.png"
)

plt.show()


# =====================================================
# 8. SOURCE-WISE SENTIMENT ANALYSIS
# =====================================================

source_data = pd.crosstab(
    df["source"],
    df["sentiment"]
)

source_data = source_data.reindex(
    columns=["Positive", "Neutral", "Negative"],
    fill_value=0
)

source_data.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Sentiment Analysis by Source")
plt.xlabel("Review Source")
plt.ylabel("Number of Reviews")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    CHART_DIR / "03_source_analysis.png"
)

plt.show()


# =====================================================
# 9. WORD CLOUD
# =====================================================

all_text = " ".join(
    df["cleaned_review"].tolist()
)

wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white",
    stopwords=STOPWORDS,
    collocations=False
).generate(all_text)

plt.figure(figsize=(12, 6))

plt.imshow(
    wordcloud,
    interpolation="bilinear"
)

plt.axis("off")

plt.title("Most Frequent Words in Reviews")

plt.tight_layout()

plt.savefig(
    CHART_DIR / "04_wordcloud.png"
)

plt.show()


# =====================================================
# 10. COMPOUND SCORE DISTRIBUTION
# =====================================================

plt.figure(figsize=(9, 5))

sns.histplot(
    df["compound_score"],
    bins=15,
    kde=True
)

plt.title("Sentiment Score Distribution")
plt.xlabel("Compound Score")
plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.savefig(
    CHART_DIR / "05_score_distribution.png"
)

plt.show()


# =====================================================
# 11. POSITIVE, NEGATIVE AND NEUTRAL SCORES
# =====================================================

average_scores = df.groupby("sentiment")[
    ["positive_score", "neutral_score", "negative_score"]
].mean()

average_scores = average_scores.reindex(
    ["Positive", "Neutral", "Negative"]
)

average_scores.plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Average Sentiment Component Scores")
plt.xlabel("Sentiment")
plt.ylabel("Average Score")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    CHART_DIR / "06_average_scores.png"
)

plt.show()


# =====================================================
# 12. SAVE ANALYZED DATASET
# =====================================================

df.to_csv(
    OUTPUT_DIR / "analyzed_reviews.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nAnalyzed dataset saved successfully!")


# =====================================================
# 13. GENERATE SENTIMENT REPORT
# =====================================================

total_reviews = len(df)

percentages = (
    sentiment_counts / total_reviews * 100
).round(2)

report = {

    "project": "CodeAlpha Task 4 - Sentiment Analysis",

    "total_reviews": int(total_reviews),

    "positive_reviews": int(
        sentiment_counts["Positive"]
    ),

    "negative_reviews": int(
        sentiment_counts["Negative"]
    ),

    "neutral_reviews": int(
        sentiment_counts["Neutral"]
    ),

    "sentiment_percentages": {
        key: float(value)
        for key, value in percentages.items()
    },

    "average_compound_score": round(
        float(df["compound_score"].mean()), 4
    )

}

with open(
    OUTPUT_DIR / "sentiment_report.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


# =====================================================
# 14. GENERATE TEXT SUMMARY
# =====================================================

summary = f"""
CODEALPHA TASK 4 - SENTIMENT ANALYSIS REPORT
=============================================

Total Reviews: {total_reviews}

Positive Reviews:
{sentiment_counts["Positive"]}

Negative Reviews:
{sentiment_counts["Negative"]}

Neutral Reviews:
{sentiment_counts["Neutral"]}

Positive Percentage:
{percentages["Positive"]}%

Negative Percentage:
{percentages["Negative"]}%

Neutral Percentage:
{percentages["Neutral"]}%

Average Compound Score:
{df["compound_score"].mean():.4f}

Technology Used:
Python, Pandas, NLP, VADER, Matplotlib, Seaborn

Project Status: Successfully Completed
"""

with open(
    OUTPUT_DIR / "sentiment_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(summary)


# =====================================================
# 15. FINAL OUTPUT
# =====================================================

print("\n" + "=" * 60)

print("FINAL SENTIMENT ANALYSIS REPORT")

print("=" * 60)

print(summary)

print("\nAll files saved successfully!")

print("Dataset: reviews.csv")

print("Output folder:", OUTPUT_DIR)

print("Charts folder:", CHART_DIR)

print("\nPROJECT COMPLETED SUCCESSFULLY!")

print("=" * 60)
