from pathlib import Path
import sys
from transformers import AutoTokenizer


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()

    def isatty(self):
        return False


def main():
    output_path = Path(__file__).resolve().parent / "bonus_multilingual_tamil_output.txt"
    orig_stdout = sys.stdout

    with open(output_path, "w", encoding="utf-8") as log_file:
        sys.stdout = Tee(orig_stdout, log_file)
        try:
            print("=" * 60)
            print("BONUS CHALLENGE: MULTILINGUAL TOKENIZER ON TAMIL TEXT")
            print("=" * 60)

            model_name = "xlm-roberta-base"
            tokenizer = AutoTokenizer.from_pretrained(model_name)

            tamil_sentences = [
                "நான் இன்று பெங்களூருவில் இருந்து வேலை செய்கிறேன்.",
                "புதிய மாடல் மிகவும் வேகமாகவும் துல்லியமாகவும் இயங்குகிறது.",
            ]

            for idx, sent in enumerate(tamil_sentences, start=1):
                encoded = tokenizer(sent, return_tensors="pt")
                input_ids = encoded["input_ids"][0].tolist()
                attention_mask = encoded["attention_mask"][0].tolist()
                tokens = tokenizer.convert_ids_to_tokens(input_ids)
                unk_count = sum(1 for t in tokens if t == tokenizer.unk_token)

                print(f"\nTamil Sentence {idx}: {sent}")
                print(f"Tokens         : {tokens}")
                print(f"Token Count    : {len(tokens)}")
                print(f"input_ids      : {input_ids}")
                print(f"attention_mask : {attention_mask}")
                print(f"<unk> Count    : {unk_count}")

            print("\n" + "=" * 60)
            print("OBSERVATIONS")
            print("=" * 60)
            observations = (
                "1. XLM-RoBERTa uses SentencePiece (Unigram subword tokenization), so it splits Tamil "
                "words into subword pieces prefixed with '▁' (word boundary) rather than WordPiece '##'.\n"
                "2. Because Tamil is included in XLM-RoBERTa's multilingual pretraining corpus and "
                "250k vocabulary, Tamil characters/morphemes are preserved cleanly without falling back "
                "to <unk> (unlike English-only models such as distilbert-base-uncased or bert-base-uncased, "
                "which heavily fragment or <unk> non-Latin scripts).\n"
                "3. Agglutinative Tamil words with case/verb suffixes break into multiple subword pieces, "
                "increasing sequence length compared to short English sentences."
            )
            print(observations)
            print(f"\n[Saved output to: {output_path}]")
        finally:
            sys.stdout = orig_stdout


if __name__ == "__main__":
    main()