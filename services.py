import nltk

nltk.download("punkt_tab")

from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx

from math import ceil

max_chars = 5000
max_sentences = 60
vectorizer = TfidfVectorizer()


def summarize(text: str):
    if not text:
        raise ValueError("Text must be provided")

    if len(text) >= max_chars:
        raise ValueError(f"Text is too long; max length is {max_chars} characters")

    sentences = sent_tokenize(text)[:max_sentences]
    num_sentences = ceil(len(sentences) / 2)  # for summary

    X = vectorizer.fit_transform(sentences)
    similarities = cosine_similarity(X)

    graph = nx.from_numpy_array(similarities)
    # TextRank
    scores = nx.pagerank(graph)

    sorted_sliced = sorted(scores.items(), key=lambda x: x[1], reverse=True)[
        :num_sentences
    ]
    print(sorted_sliced)

    ascending = sorted(sorted_sliced, key=lambda x: x[0])
    summary = ""
    for i, _ in ascending:
        summary += sentences[i] + " "

    return summary
