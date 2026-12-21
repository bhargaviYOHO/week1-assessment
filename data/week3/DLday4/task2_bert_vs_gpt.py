from pathlib import Path
import sys
from transformers import pipeline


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


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def print_comparison_table():
    rows = [
        (
            "Architecture",
            "Encoder-only Transformer (bidirectional)",
            "Decoder-only Transformer (causal / left-to-right)",
        ),
        (
            "Reads / Writes",
            "Reads full context bidirectionally; predicts/classifies",
            "Reads left-to-right; generates autoregressively token by token",
        ),
        (
            "Best For",
            "Understanding context, classification, NER, fill-mask",
            "Text generation, drafting replies, completion, summarization",
        ),
        (
            "Example Tasks",
            "Ticket classification, sentiment analysis, masked words",
            "Customer support replies, story/code drafting, chat",
        ),
    ]

    col_w = [16, 54, 58]
    sep = "+" + "+".join("-" * (w + 2) for w in col_w) + "+"
    header = (
        f"| {'Aspect':<{col_w[0]}} "
        f"| {'BERT':<{col_w[1]}} "
        f"| {'GPT':<{col_w[2]}} |"
    )

    print(sep)
    print(header)
    print(sep)
    for aspect, bert_val, gpt_val in rows:
        print(
            f"| {aspect:<{col_w[0]}} "
            f"| {bert_val:<{col_w[1]}} "
            f"| {gpt_val:<{col_w[2]}} |"
        )
        print(sep)


def main():
    output_path = Path(__file__).resolve().parent / "task2_bert_vs_gpt_output.txt"
    orig_stdout = sys.stdout

    with open(output_path, "w", encoding="utf-8") as log_file:
        sys.stdout = Tee(orig_stdout, log_file)
        try:
            print("=" * 60)
            print("1. FILL-MASK PIPELINE ('bert-base-uncased')")
            print("=" * 60)

            fill_mask = pipeline("fill-mask", model="bert-base-uncased")
            mask_sentences = [
                "The user could not log in because the [MASK] expired.",
                "Please attach the payment [MASK] so finance can verify the transfer.",
                "Our deployment pipeline failed due to a missing [MASK] variable.",
            ]

            for sent in mask_sentences:
                preds = fill_mask(sent, top_k=3)
                print(f"\nSentence: {sent}")
                for p in preds:
                    print(
                        f"  -> {p['token_str']:<12} | score: {p['score']:.4f} | full: {p['sequence']}"
                    )

            print("\n" + "=" * 60)
            print("2. TEXT GENERATION PIPELINE ('gpt2')")
            print("=" * 60)

            generator = pipeline("text-generation", model="gpt2")
            prompt = "Hello there, thanks for reaching out to our support team regarding"

            for i in range(3):
                out = generator(
                    prompt,
                    max_new_tokens=30,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=generator.tokenizer.eos_token_id,
                )
                print(f"\nContinuation {i + 1}:")
                print(out[0]["generated_text"])

            print("\n" + "=" * 60)
            print("3. MODEL PARAMETER COUNTS")
            print("=" * 60)

            bert_total, bert_trainable = count_parameters(fill_mask.model)
            gpt2_total, gpt2_trainable = count_parameters(generator.model)

            print(
                f"bert-base-uncased -> Total params: {bert_total:,} ({bert_total / 1e6:.2f}M) | "
                f"Trainable: {bert_trainable:,}"
            )
            print(
                f"gpt2              -> Total params: {gpt2_total:,} ({gpt2_total / 1e6:.2f}M) | "
                f"Trainable: {gpt2_trainable:,}"
            )

            print("\n" + "=" * 60)
            print("4. BERT VS GPT COMPARISON TABLE")
            print("=" * 60)
            print_comparison_table()

            print("\n" + "=" * 60)
            print("5. MODEL SELECTION RATIONALE (4 LINES)")
            print("=" * 60)

            rationale = (
                "BERT reads the entire ticket bidirectionally at once, capturing full context to assign "
                "accurate labels like Billing or Technical. GPT uses a causal decoder that generates text "
                "one token at a time from preceding words, making it ideal for fluent reply drafting. "
                "Choosing BERT for classification gives reliable routing without rambling, while GPT "
                "produces natural, helpful responses tailored to the customer's issue."
            )
            print(rationale)
            print(f"\n[Saved output to: {output_path}]")
        finally:
            sys.stdout = orig_stdout


if __name__ == "__main__":
    main()