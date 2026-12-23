import tiktoken


def inspect_tokenisation(text: str, enc_a_name: str, enc_b_name: str) -> None:
    enc_a = tiktoken.get_encoding(enc_a_name)
    enc_b = tiktoken.get_encoding(enc_b_name)

    ids_a = enc_a.encode(text)
    ids_b = enc_b.encode(text)

    pieces_a = [enc_a.decode([i]) for i in ids_a]
    pieces_b = [enc_b.decode([i]) for i in ids_b]

    print(f"Text: {text!r}\n")

    for name, ids, pieces in [
        (enc_a_name, ids_a, pieces_a),
        (enc_b_name, ids_b, pieces_b),
    ]:
        print(f"Tokenizer: {name} | Token count: {len(ids)}")
        print(f"Token IDs: {ids}")
        print(f"Pieces:    {pieces}\n")

    only_a = [p for p in pieces_a if p not in pieces_b]
    only_b = [p for p in pieces_b if p not in pieces_a]
    print("Differences in token pieces:")
    print(f"  Only in {enc_a_name}: {only_a}")
    print(f"  Only in {enc_b_name}: {only_b}")


def main() -> None:
    sample_sentences = [
        "Tokenisation splits words like 'unbelievable', 'multi-modal', and '12,345' differently.",
        "बड़े भाषा मॉडल विशाल डेटा से भाषा के पैटर्न सीखते हैं।",
    ]

    for idx, sentence in enumerate(sample_sentences, start=1):
        print("=" * 75)
        print(f"Example {idx}")
        print("=" * 75)
        inspect_tokenisation(sentence, "cl100k_base", "o200k_base")


if __name__ == "__main__":
    main()