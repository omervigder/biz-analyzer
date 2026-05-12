"""NLP and text analysis tool — sentiment, topic modeling, entity extraction.

Supports:
- Sentiment analysis (using TextBlob or LLM-based)
- Topic modeling (LDA / NMF)
- Text classification
- Keyword/entity extraction
- Review summarization
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def analyze_sentiment(
    texts: list[str | dict[str, Any]],
    text_field: str = "text",
    granularity: str = "document",
) -> dict[str, Any]:
    """Analyze sentiment of text documents.

    Uses TextBlob for lightweight sentiment scoring.

    Args:
        texts: List of text strings or dicts containing text
        text_field: If texts are dicts, which field contains the text
        granularity: "document" (per-text) or "aggregate" (overall summary)

    Returns:
        dict with sentiment scores and distribution
    """
    if not texts:
        return {"sentiments": [], "aggregate": {}, "diagnostics": {"error": "No texts provided"}}

    logger.info(f"Analyzing sentiment: {len(texts)} documents")

    try:
        from textblob import TextBlob
    except ImportError:
        # Fallback: simple keyword-based sentiment
        return _keyword_sentiment(texts, text_field)

    # Extract text strings
    text_strings = []
    for item in texts:
        if isinstance(item, str):
            text_strings.append(item)
        elif isinstance(item, dict):
            text_strings.append(str(item.get(text_field, "")))
        else:
            text_strings.append(str(item))

    # Analyze each document
    results = []
    polarities = []
    subjectivities = []

    for text in text_strings:
        if not text.strip():
            continue
        blob = TextBlob(text)
        polarity = float(blob.sentiment.polarity)  # -1 to 1
        subjectivity = float(blob.sentiment.subjectivity)  # 0 to 1

        polarities.append(polarity)
        subjectivities.append(subjectivity)

        label = "positive" if polarity > 0.1 else ("negative" if polarity < -0.1 else "neutral")

        results.append({
            "text_preview": text[:100] + ("..." if len(text) > 100 else ""),
            "polarity": round(polarity, 3),
            "subjectivity": round(subjectivity, 3),
            "label": label,
        })

    # Aggregate statistics
    if polarities:
        pos_count = sum(1 for p in polarities if p > 0.1)
        neg_count = sum(1 for p in polarities if p < -0.1)
        neu_count = len(polarities) - pos_count - neg_count

        aggregate = {
            "mean_polarity": round(float(np.mean(polarities)), 3),
            "mean_subjectivity": round(float(np.mean(subjectivities)), 3),
            "positive_pct": round(pos_count / len(polarities) * 100, 1),
            "negative_pct": round(neg_count / len(polarities) * 100, 1),
            "neutral_pct": round(neu_count / len(polarities) * 100, 1),
            "overall_label": "positive" if np.mean(polarities) > 0.1 else (
                "negative" if np.mean(polarities) < -0.1 else "neutral"
            ),
        }
    else:
        aggregate = {}

    return {
        "sentiments": results if granularity == "document" else [],
        "aggregate": aggregate,
        "document_count": len(results),
        "diagnostics": {
            "method": "TextBlob",
            "granularity": granularity,
        },
        "confidence": 0.75,  # TextBlob is lightweight, not as accurate as LLM
    }


def extract_topics(
    texts: list[str | dict[str, Any]],
    text_field: str = "text",
    n_topics: int = 5,
    n_words_per_topic: int = 8,
) -> dict[str, Any]:
    """Extract topics from a collection of texts using NMF.

    Args:
        texts: List of text strings or dicts
        text_field: Field name if texts are dicts
        n_topics: Number of topics to discover
        n_words_per_topic: Number of top words per topic

    Returns:
        dict with topics, keywords, and document-topic assignments
    """
    if not texts or len(texts) < 5:
        return {"topics": [], "diagnostics": {"error": "Need at least 5 documents"}}

    logger.info(f"Extracting topics: {len(texts)} documents, n_topics={n_topics}")

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import NMF

        # Extract text strings
        text_strings = []
        for item in texts:
            if isinstance(item, str):
                text_strings.append(item)
            elif isinstance(item, dict):
                text_strings.append(str(item.get(text_field, "")))
            else:
                text_strings.append(str(item))

        # Filter empty strings
        text_strings = [t for t in text_strings if t.strip()]
        if len(text_strings) < 5:
            return {"topics": [], "diagnostics": {"error": "Insufficient non-empty texts"}}

        # TF-IDF vectorization
        vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words="english",
            min_df=2,
            max_df=0.95,
        )
        tfidf_matrix = vectorizer.fit_transform(text_strings)
        feature_names = vectorizer.get_feature_names_out()

        # NMF topic modeling
        n_topics = min(n_topics, len(text_strings) // 2, tfidf_matrix.shape[1])
        nmf = NMF(n_components=n_topics, random_state=42, max_iter=200)
        doc_topics = nmf.fit_transform(tfidf_matrix)

        # Extract topic keywords
        topics = []
        for topic_idx, topic_weights in enumerate(nmf.components_):
            top_word_indices = topic_weights.argsort()[-n_words_per_topic:][::-1]
            keywords = [
                {"word": feature_names[i], "weight": round(float(topic_weights[i]), 3)}
                for i in top_word_indices
            ]
            topics.append({
                "topic_id": topic_idx,
                "keywords": keywords,
                "label": f"Topic {topic_idx + 1}: {', '.join(k['word'] for k in keywords[:3])}",
                "document_count": int((doc_topics[:, topic_idx] > 0.1).sum()),
            })

        return {
            "topics": topics,
            "n_documents": len(text_strings),
            "diagnostics": {
                "method": "NMF (Non-negative Matrix Factorization)",
                "n_topics": n_topics,
                "vocabulary_size": len(feature_names),
                "reconstruction_error": round(float(nmf.reconstruction_err_), 3),
            },
            "confidence": 0.72,
        }

    except Exception as e:
        logger.error(f"Topic extraction failed: {e}")
        return {"topics": [], "diagnostics": {"error": str(e)}, "confidence": 0.3}


def extract_keywords(
    text: str,
    n_keywords: int = 20,
    include_bigrams: bool = True,
) -> dict[str, Any]:
    """Extract keywords and key phrases from text.

    Uses TF-IDF-like frequency scoring.

    Args:
        text: Input text
        n_keywords: Number of keywords to extract
        include_bigrams: Whether to include 2-word phrases

    Returns:
        dict with ranked keywords
    """
    if not text or len(text) < 50:
        return {"keywords": [], "diagnostics": {"error": "Text too short"}}

    # Simple stopword list
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "as", "into", "through", "during", "before", "after", "above", "below",
        "between", "out", "off", "over", "under", "again", "further", "then",
        "once", "here", "there", "when", "where", "why", "how", "all", "each",
        "every", "both", "few", "more", "most", "other", "some", "such", "no",
        "nor", "not", "only", "own", "same", "so", "than", "too", "very",
        "just", "because", "but", "and", "or", "if", "while", "this", "that",
        "these", "those", "it", "its", "i", "me", "my", "we", "our", "you",
        "your", "he", "him", "his", "she", "her", "they", "them", "their",
        "what", "which", "who", "whom", "up", "about", "also", "much",
    }

    # Tokenize
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    words = [w for w in words if w not in stopwords]

    # Unigram frequencies
    word_freq = Counter(words)

    # Bigram frequencies
    bigram_freq: Counter = Counter()
    if include_bigrams:
        for i in range(len(words) - 1):
            bigram = f"{words[i]} {words[i+1]}"
            bigram_freq[bigram] += 1

    # Combine and score
    keywords = []
    for word, count in word_freq.most_common(n_keywords):
        keywords.append({
            "keyword": word,
            "frequency": count,
            "type": "unigram",
            "score": round(count / len(words) * 100, 3),
        })

    if include_bigrams:
        for bigram, count in bigram_freq.most_common(n_keywords // 2):
            if count >= 2:
                keywords.append({
                    "keyword": bigram,
                    "frequency": count,
                    "type": "bigram",
                    "score": round(count / (len(words) - 1) * 100, 3),
                })

    # Sort by score
    keywords.sort(key=lambda x: x["score"], reverse=True)

    return {
        "keywords": keywords[:n_keywords],
        "total_words": len(words),
        "unique_words": len(word_freq),
        "diagnostics": {"method": "frequency-based", "include_bigrams": include_bigrams},
    }


def compare_texts(
    text_a: str,
    text_b: str,
    label_a: str = "Text A",
    label_b: str = "Text B",
) -> dict[str, Any]:
    """Compare two texts for similarity, tone differences, and vocabulary gap.

    Useful for comparing competitor product descriptions vs. ours.

    Args:
        text_a: First text
        text_b: Second text
        label_a: Label for first text
        label_b: Label for second text

    Returns:
        dict with comparison metrics
    """
    try:
        from textblob import TextBlob

        blob_a = TextBlob(text_a)
        blob_b = TextBlob(text_b)

        # Sentiment comparison
        sentiment_a = {"polarity": round(float(blob_a.sentiment.polarity), 3),
                       "subjectivity": round(float(blob_a.sentiment.subjectivity), 3)}
        sentiment_b = {"polarity": round(float(blob_b.sentiment.polarity), 3),
                       "subjectivity": round(float(blob_b.sentiment.subjectivity), 3)}
    except ImportError:
        sentiment_a = {"polarity": 0, "subjectivity": 0}
        sentiment_b = {"polarity": 0, "subjectivity": 0}

    # Vocabulary analysis
    words_a = set(re.findall(r"\b[a-zA-Z]{3,}\b", text_a.lower()))
    words_b = set(re.findall(r"\b[a-zA-Z]{3,}\b", text_b.lower()))

    shared = words_a & words_b
    unique_a = words_a - words_b
    unique_b = words_b - words_a

    # Jaccard similarity
    jaccard = len(shared) / len(words_a | words_b) if (words_a | words_b) else 0

    return {
        "similarity": {
            "jaccard": round(jaccard, 3),
            "shared_vocabulary_pct": round(len(shared) / max(len(words_a | words_b), 1) * 100, 1),
        },
        "sentiment_comparison": {
            label_a: sentiment_a,
            label_b: sentiment_b,
            "polarity_gap": round(abs(sentiment_a["polarity"] - sentiment_b["polarity"]), 3),
            "more_emotional": label_a if sentiment_a["subjectivity"] > sentiment_b["subjectivity"] else label_b,
        },
        "vocabulary": {
            "shared_count": len(shared),
            f"unique_to_{label_a}": sorted(list(unique_a))[:20],
            f"unique_to_{label_b}": sorted(list(unique_b))[:20],
        },
        "length_comparison": {
            label_a: {"words": len(text_a.split()), "chars": len(text_a)},
            label_b: {"words": len(text_b.split()), "chars": len(text_b)},
        },
    }


def _keyword_sentiment(texts: list, text_field: str) -> dict[str, Any]:
    """Fallback keyword-based sentiment analysis when TextBlob is unavailable."""
    positive_words = {
        "good", "great", "excellent", "amazing", "wonderful", "fantastic",
        "love", "best", "perfect", "happy", "satisfied", "recommend",
        "quality", "beautiful", "awesome", "outstanding", "impressive",
    }
    negative_words = {
        "bad", "terrible", "horrible", "awful", "worst", "hate", "poor",
        "disappointing", "broken", "waste", "useless", "frustrated",
        "annoying", "defective", "overpriced", "cheap", "slow",
    }

    results = []
    for item in texts:
        text = item if isinstance(item, str) else str(item.get(text_field, ""))
        words = set(text.lower().split())
        pos = len(words & positive_words)
        neg = len(words & negative_words)
        total = pos + neg or 1
        polarity = (pos - neg) / total

        results.append({
            "text_preview": text[:100],
            "polarity": round(polarity, 3),
            "label": "positive" if polarity > 0 else ("negative" if polarity < 0 else "neutral"),
        })

    polarities = [r["polarity"] for r in results]
    return {
        "sentiments": results,
        "aggregate": {
            "mean_polarity": round(float(np.mean(polarities)) if polarities else 0, 3),
            "positive_pct": round(sum(1 for p in polarities if p > 0) / max(len(polarities), 1) * 100, 1),
            "negative_pct": round(sum(1 for p in polarities if p < 0) / max(len(polarities), 1) * 100, 1),
        },
        "document_count": len(results),
        "diagnostics": {"method": "keyword-based (fallback)"},
        "confidence": 0.55,
    }
