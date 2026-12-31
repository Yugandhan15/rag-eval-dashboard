import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def make_chunks(pages, size=150, overlap=30):
    chunks = []
    for number, page in enumerate(pages, start=1):
        words = page.split()
        for i in range(0, len(words), size - overlap):
            chunks.append((number, " ".join(words[i:i + size])))
    return chunks


def build(texts, encode):
    """Return three functions that rank chunk indexes for a question."""
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts)
    vectors = encode(texts)

    def tfidf(q):
        scores = (matrix @ vectorizer.transform([q]).T).toarray().ravel()
        return np.argsort(-scores, kind="stable")

    def embeddings(q):
        return np.argsort(-(vectors @ encode([q])[0]), kind="stable")

    def hybrid(q):
        # Reciprocal rank fusion of the two rankings
        total = np.zeros(len(texts))
        for order in (tfidf(q), embeddings(q)):
            total[order] += 1 / (60 + np.arange(1, len(texts) + 1))
        return np.argsort(-total, kind="stable")

    return {"TF-IDF": tfidf, "Embeddings": embeddings, "Hybrid": hybrid}


def evaluate(methods, chunks, questions, k=3):
    """Hit rate, mean reciprocal rank and speed for each method."""
    rows = []
    for name, search in methods.items():
        hits, reciprocal = 0, 0.0
        start = time.perf_counter()
        for question, page in questions:
            found = [chunks[i][0] for i in search(question)[:k]]
            if page in found:
                hits += 1
                reciprocal += 1 / (found.index(page) + 1)
        rows.append({
            "Method": name,
            "Hit rate": round(hits / len(questions), 3),
            "MRR": round(reciprocal / len(questions), 3),
            "ms per question": round(
                1000 * (time.perf_counter() - start) / len(questions), 1)})
    return rows
