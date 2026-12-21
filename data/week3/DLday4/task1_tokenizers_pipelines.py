from transformers import AutoTokenizer, pipeline


def main():
    print("=" * 60)
    print("1. TOKENISATION WITH AutoTokenizer ('distilbert-base-uncased')")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    sentences = [
        "Transformers make NLP tasks much faster to prototype.",
        "I deployed the model on a local machine today.",
        "Tokenizers convert raw text into numerical IDs.",
    ]

    encoded = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")

    for i, sentence in enumerate(sentences):
        input_ids = encoded["input_ids"][i].tolist()
        attention_mask = encoded["attention_mask"][i].tolist()
        tokens = tokenizer.convert_ids_to_tokens(input_ids)

        print(f"\nSentence {i + 1}: {sentence}")
        print(f"Tokens         : {tokens}")
        print(f"input_ids      : {input_ids}")
        print(f"attention_mask : {attention_mask}")

    print("\n" + "=" * 60)
    print("2. RARE WORD SUB-WORD SPLITTING")
    print("=" * 60)

    rare_words = ["antidisestablishmentarianism", "bengaluruite", "kumbhakarana"]
    for word in rare_words:
        subwords = tokenizer.tokenize(word)
        subword_ids = tokenizer.convert_tokens_to_ids(subwords)
        print(f"Word     : {word}")
        print(f"Subwords : {subwords}")
        print(f"Token IDs: {subword_ids}\n")

    print("=" * 60)
    print("3. SENTIMENT ANALYSIS PIPELINE (5 SENTENCES)")
    print("=" * 60)

    sentiment_pipe = pipeline("sentiment-analysis")
    reviews = [
        "The new update completely fixed the lag and feels super smooth!",
        "Customer support took three days just to give a copy-paste reply.",
        "The delivery arrived on time, though the outer box was slightly dented.",
        "Best purchase I have made all year, totally worth the price.",
        "The app crashes every time I try to export my report.",
    ]

    sentiment_results = sentiment_pipe(reviews)
    for text, res in zip(reviews, sentiment_results):
        print(f"Text  : {text}")
        print(f"Result: {res['label']} (score: {res['score']:.4f})\n")

    print("=" * 60)
    print("4. NER PIPELINE")
    print("=" * 60)

    ner_pipe = pipeline("ner", aggregation_strategy="simple")
    ner_text = "Ravi from Yoho Technologies paid Rs. 45000 in Chennai on 12 March"
    entities = ner_pipe(ner_text)

    print(f"Input Text: {ner_text}\n")
    for ent in entities:
        print(
            f"Entity: {ent['word']:<20} | Group: {ent['entity_group']:<8} | "
            f"Score: {ent['score']:.4f} | Spans: ({ent['start']}, {ent['end']})"
        )

    print("\n" + "=" * 60)
    print("5. ZERO-SHOT CLASSIFICATION PIPELINE")
    print("=" * 60)

    zero_shot_pipe = pipeline("zero-shot-classification")
    ticket = (
        "My debit card was charged twice for the annual subscription renewal, "
        "and the extra amount has not been refunded yet."
    )
    candidate_labels = ["Billing", "Technical", "Account"]

    zs_result = zero_shot_pipe(ticket, candidate_labels=candidate_labels)
    print(f"Ticket        : {ticket}")
    print(f"Top Prediction: {zs_result['labels'][0]} (score: {zs_result['scores'][0]:.4f})\n")
    print("All candidate scores:")
    for label, score in zip(zs_result["labels"], zs_result["scores"]):
        print(f"  - {label:<10}: {score:.4f}")


if __name__ == "__main__":
    main()