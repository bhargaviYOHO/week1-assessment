import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split


TICKETS = [
    "I was charged twice for my subscription",
    "The app crashes when I open settings",
    "Please reset my password, cannot log in",
    "Refund not received for cancelled order",
    "Error 500 when uploading a file",
    "How do I change my registered email",
]


def preprocess_text(text: str) -> str:
    lowered = text.lower()
    no_punct = re.sub(r"[^a-z0-9\s]", " ", lowered)
    tokens = no_punct.split()
    return " ".join(tokens)


def build_labelled_30_tickets() -> tuple[list[str], list[str]]:
    """Create 30 labelled support tickets across 5 categories (6 per class)."""
    samples = [
        # billing (6)
        ("I was charged twice for my subscription", "billing"),
        ("Double billing on my credit card this month", "billing"),
        ("Subscription renewal invoice shows wrong amount", "billing"),
        ("Card declined when paying for pro plan", "billing"),
        ("Need GST invoice for my recent payment", "billing"),
        ("Automatic charge happened after cancelling plan", "billing"),
        # bug / crash (6)
        ("The app crashes when I open settings", "bug"),
        ("Error 500 when uploading a file", "bug"),
        ("Dashboard freezes after latest update", "bug"),
        ("Export button does not respond on mobile", "bug"),
        ("Screen goes blank when viewing reports", "bug"),
        ("Upload fails with unexpected server error", "bug"),
        # auth / login (6)
        ("Please reset my password, cannot log in", "auth"),
        ("Cannot log in to my account", "auth"),
        ("Forgot password link never arrived in inbox", "auth"),
        ("Two factor authentication code is not working", "auth"),
        ("Account locked after too many login attempts", "auth"),
        ("Session logs me out immediately after sign in", "auth"),
        # refund / order (6)
        ("Refund not received for cancelled order", "refund"),
        ("Order status stuck on pending for five days", "refund"),
        ("Wrong item delivered in my recent order", "refund"),
        ("Requesting full refund for damaged product", "refund"),
        ("Cancelled order still marked as shipped", "refund"),
        ("Partial refund missing from bank statement", "refund"),
        # account / profile (6)
        ("How do I change my registered email", "account"),
        ("Unable to update phone number in profile", "account"),
        ("How to delete my account permanently", "account"),
        ("Change workspace name and team settings", "account"),
        ("Update billing address on account profile", "account"),
        ("Request data export for my account", "account"),
    ]
    texts = [preprocess_text(t) for t, _ in samples]
    labels = [lbl for _, lbl in samples]
    return texts, labels


def main():
    lines = []

    # 1. Lowercase, remove punctuation, and tokenise the 6 tickets
    tokenized_tickets = [preprocess_text(t).split() for t in TICKETS]
    lines.append("--- Tokenised Support Tickets ---")
    for idx, toks in enumerate(tokenized_tickets, start=1):
        lines.append(f"Ticket {idx}: {toks}")

    # 2. Build TF-IDF features on preprocessed tickets
    cleaned_tickets = [" ".join(toks) for toks in tokenized_tickets]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(cleaned_tickets)
    feature_names = vectorizer.get_feature_names_out()

    lines.append(f"\nTF-IDF Matrix Shape: {tfidf_matrix.shape}")

    row_1 = tfidf_matrix[0].toarray().ravel()
    top_5_indices = np.argsort(row_1)[::-1][:5]
    top_5_words = [
        (str(feature_names[i]), round(float(row_1[i]), 4))
        for i in top_5_indices
        if row_1[i] > 0
    ]
    lines.append(f"Top words of Ticket 1: {top_5_words}")

    # 3. Cosine similarity with 'cannot log in to my account'
    query = "cannot log in to my account"
    query_vec = vectorizer.transform([preprocess_text(query)])
    similarities = cosine_similarity(query_vec, tfidf_matrix).ravel()
    best_idx = int(np.argmax(similarities))

    lines.append(f"\nQuery: '{query}'")
    for idx, score in enumerate(similarities, start=1):
        lines.append(f"  Similarity with Ticket {idx} ('{TICKETS[idx - 1]}'): {score:.4f}")
    lines.append(
        f"Most similar ticket: Ticket {best_idx + 1} -> '{TICKETS[best_idx]}' "
        f"(score: {similarities[best_idx]:.4f})"
    )

    # 4. Train LogisticRegression on 30 labelled tickets
    texts_30, labels_30 = build_labelled_30_tickets()
    X_train, X_test, y_train, y_test = train_test_split(
        texts_30, labels_30, test_size=0.2, random_state=42, stratify=labels_30
    )

    clf_vectorizer = TfidfVectorizer()
    X_train_tfidf = clf_vectorizer.fit_transform(X_train)
    X_test_tfidf = clf_vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_tfidf, y_train)
    y_pred = clf.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)

    lines.append(f"\nLogisticRegression Accuracy on 30-ticket set (test split): {acc:.4f}")

    # 5. Explain in 3 lines what TF-IDF measures
    tfidf_explanation = (
        "TF-IDF measures how important a word is to a specific document relative to a collection of documents.\n"
        "Term Frequency (TF) increases when a word appears often in a ticket, while Inverse Document Frequency (IDF) penalises common words.\n"
        "As a result, distinctive domain terms get higher weights than generic words shared across many tickets."
    )
    lines.append("\n--- What TF-IDF Measures (3 Lines) ---")
    lines.append(tfidf_explanation)

    output_text = "\n".join(lines) + "\n"
    print(output_text, end="")

    out_dir = Path(__file__).resolve().parent
    (out_dir / "task1_preprocessing_tfidf_output.txt").write_text(output_text, encoding="utf-8")


if __name__ == "__main__":
    main()