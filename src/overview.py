"""Extract complete, complementary sentences from a small set of abstracts."""
import math
import re
from collections import Counter

from preprocess import STOPWORDS, tokenize


def words(text):
    return [w for w in tokenize(text) if w not in STOPWORDS and len(w) > 1]


def cosine(a, b):
    # Both sparse vectors are already normalized.
    return sum(weight * b.get(term, 0) for term, weight in a.items())


def extract(query, papers):
    candidates = []
    frequency = Counter()
    for paper in papers:
        text = " ".join(paper["abstract"][:5000].split())
        for position, sentence in enumerate(re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)):
            if not 55 <= len(sentence) <= 280 or sentence[-1] not in ".!?":
                continue
            if re.search(r'[$\\]|https?://|\[\d|^(We |Our |It |This |These |They |Here |In this |However,|Furthermore,|Moreover,|Thus,)', sentence):
                continue
            if re.search(r"^(Those |Such |To address |First,|Second,|Finally,|In particular,)|\b(we|our|this paper|this study)\b", sentence, re.I):
                continue
            tokens = words(sentence)
            if len(tokens) < 5:
                continue
            frequency.update(set(tokens))
            candidates.append((paper["doc_id"], sentence, tokens, position))

    def vector(tokens):
        weights = {}
        for term, count in Counter(tokens).items():
            idf = 1 + math.log((1 + len(candidates)) / (1 + frequency[term]))
            weights[term] = (1 + math.log(count)) * idf
        norm = math.sqrt(sum(x*x for x in weights.values())) or 1
        return {t: x / norm for t, x in weights.items()}

    target = vector(words(query))
    topics = vector([w for p in papers for w in words(p["title"][:500])])
    pool = []
    for doc, sentence, tokens, position in candidates:
        v = vector(tokens)
        # Titles provide context even for semantic matches without literal overlap.
        relevance = 0.6 * cosine(v, target) + 0.4 * cosine(v, topics)
        if relevance > 0.035:
            lead = 0.14 if sentence.lower().startswith(query.strip() + " ") else 0
            pool.append((relevance + lead + 0.09 / (1 + position), doc, sentence, v))

    selected = []
    while pool and len(selected) < 3:
        best = max(pool, key=lambda row: row[0])
        _, source, sentence, chosen = best
        selected.append({"doc_id": source, "sentence": sentence})
        # Discount repeated ideas and use at most one excerpt per source.
        remaining = []
        for score, doc, text, v in pool:
            similarity = cosine(v, chosen)
            if doc != source and similarity < 0.7 and score > 0.22 * similarity:
                remaining.append((score - 0.22 * similarity, doc, text, v))
        pool = remaining
    return selected
