import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    return " ".join(tokens)


def build_dataset(n_per_class: int = 120):
    templates = {
        "billing": [
            "charged twice on my invoice this month",
            "refund for cancelled order is still pending",
            "wrong gst amount shown on receipt",
            "card payment failed but money deducted",
        ],
        "technical": [
            "app crashes every time i open settings",
            "api returns 500 error on login",
            "otp sms is not arriving on my phone",
            "dashboard charts fail to load in chrome",
        ],
        "delivery": [
            "package delayed by three days without update",
            "courier marked delivered but nothing received",
            "damaged box arrived at my doorstep",
            "need to reschedule delivery slot for tomorrow",
        ],
    }
    texts, labels = [], []
    for label, phrases in templates.items():
        for i in range(n_per_class):
            base = phrases[i % len(phrases)]
            texts.append(f"{base}! ticket #{i}")
            labels.append(label)
    return texts, labels


class SimpleEmbeddings:
    def __init__(self, vectors: dict[str, np.ndarray]):
        self.vectors = vectors
        self.vector_size = len(next(iter(vectors.values())))

    def __contains__(self, word: str) -> bool:
        return word in self.vectors

    def __getitem__(self, word: str) -> np.ndarray:
        return self.vectors[word]

    def most_similar(self, positive=None, negative=None, topn=5):
        target = np.zeros(self.vector_size, dtype=np.float64)
        excluded = set()
        if isinstance(positive, str):
            target += self.vectors[positive]
            excluded.add(positive)
        else:
            for w in positive or []:
                if w in self.vectors:
                    target += self.vectors[w]
                    excluded.add(w)
        for w in negative or []:
            if w in self.vectors:
                target -= self.vectors[w]
                excluded.add(w)

        norm_t = np.linalg.norm(target) + 1e-12
        scores = []
        for w, vec in self.vectors.items():
            if w in excluded:
                continue
            sim = float(np.dot(target, vec) / (norm_t * (np.linalg.norm(vec) + 1e-12)))
            scores.append((w, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:topn]


def load_embeddings():
    try:
        import gensim.downloader as api

        kv = api.load("glove-wiki-gigaword-50")
        return kv, "glove-wiki-gigaword-50"
    except Exception:
        pass

    try:
        from gensim.models import Word2Vec

        corpus = [
            ["king", "man", "royal", "throne", "ruler"],
            ["queen", "woman", "royal", "crown", "ruler"],
            ["invoice", "billing", "refund", "payment", "charged"],
            ["crash", "error", "bug", "api", "login"],
        ] * 40
        model = Word2Vec(
            sentences=corpus,
            vector_size=50,
            window=3,
            min_count=1,
            epochs=50,
            seed=42,
        )
        return model.wv, "word2vec-local"
    except Exception:
        rng = np.random.default_rng(42)
        base = {
            "king": np.array([1.0, 0.8, 0.2, 0.0, 0.0]),
            "man": np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
            "woman": np.array([0.0, 0.0, 1.0, 0.0, 0.0]),
            "queen": np.array([0.0, 0.8, 1.0, 0.0, 0.0]),
            "invoice": np.array([0.0, 0.0, 0.0, 1.0, 0.1]),
            "billing": np.array([0.0, 0.0, 0.0, 0.9, 0.2]),
            "refund": np.array([0.0, 0.0, 0.0, 0.8, 0.0]),
            "receipt": np.array([0.0, 0.0, 0.0, 0.7, 0.1]),
            "payment": np.array([0.0, 0.0, 0.0, 0.85, 0.0]),
            "crash": np.array([0.0, 0.0, 0.0, 0.1, 1.0]),
            "error": np.array([0.0, 0.0, 0.0, 0.0, 0.9]),
            "api": np.array([0.0, 0.0, 0.0, 0.0, 0.8]),
            "login": np.array([0.0, 0.0, 0.0, 0.1, 0.75]),
            "app": np.array([0.0, 0.0, 0.0, 0.0, 0.7]),
        }
        vocab = [
            "charged", "twice", "on", "my", "this", "month", "ticket",
            "cancelled", "order", "is", "still", "pending", "wrong", "gst",
            "amount", "shown", "card", "failed", "but", "money", "deducted",
            "crashes", "every", "time", "i", "open", "settings", "returns",
            "500", "otp", "sms", "not", "arriving", "phone", "dashboard",
            "charts", "fail", "to", "load", "in", "chrome", "package",
            "delayed", "by", "three", "days", "without", "update", "courier",
            "marked", "delivered", "nothing", "received", "damaged", "box",
            "arrived", "at", "doorstep", "need", "reschedule", "delivery",
            "slot", "for", "tomorrow",
        ]
        for w in vocab:
            base[w] = rng.normal(0.0, 0.2, size=5)
        return SimpleEmbeddings(base), "numpy-fallback"


def sentence_average_vectors(texts, kv, dim: int) -> np.ndarray:
    vecs = []
    for t in texts:
        tokens = clean_text(t).split()
        present = [kv[tok] for tok in tokens if tok in kv]
        if present:
            vecs.append(np.mean(present, axis=0))
        else:
            vecs.append(np.zeros(dim, dtype=np.float32))
    return np.vstack(vecs)


def main():
    texts, labels = build_dataset(n_per_class=120)  # 360 samples
    cleaned = [clean_text(t) for t in texts]

    X_train, X_test, y_train, y_test = train_test_split(
        cleaned, labels, test_size=0.2, stratify=labels, random_state=42
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=2000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_tfidf, y_train)
    preds = clf.predict(X_test_tfidf)

    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro")
    cm = confusion_matrix(y_test, preds, labels=clf.classes_)

    print(f"TF-IDF baseline: accuracy {acc:.4f}, macro F1 {macro_f1:.4f}")
    print("Classes:", list(clf.classes_))
    print("Confusion matrix:\n", cm)

    feature_names = np.array(vectorizer.get_feature_names_out())
    for idx, cls in enumerate(clf.classes_):
        top_idx = np.argsort(clf.coef_[idx])[-10:][::-1]
        print(f"Top 10 words [{cls}]:", list(feature_names[top_idx]))

    kv, emb_name = load_embeddings()
    print(f"\nEmbeddings loaded: {emb_name}")
    for word in ["invoice", "crash"]:
        if word in kv:
            neighbors = [w for w, _ in kv.most_similar(word, topn=5)]
            print(f"5 nearest to '{word}':", neighbors)

    if all(w in kv for w in ["king", "man", "woman"]):
        analogy = kv.most_similar(positive=["king", "woman"], negative=["man"], topn=3)
        print("king - man + woman ->", analogy)

    dim = kv.vector_size
    X_train_avg = sentence_average_vectors(X_train, kv, dim)
    X_test_avg = sentence_average_vectors(X_test, kv, dim)
    avg_clf = LogisticRegression(max_iter=1000)
    avg_clf.fit(X_train_avg, y_train)
    avg_acc = accuracy_score(y_test, avg_clf.predict(X_test_avg))
    print(f"Avg embedding accuracy: {avg_acc:.4f} vs TF-IDF accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()