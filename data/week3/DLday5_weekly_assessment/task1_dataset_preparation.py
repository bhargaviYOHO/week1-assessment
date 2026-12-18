from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path("week1-assessment/data/week3/DLday5_weekly_assessment")
OUT_DIR = BASE_DIR / "data_splits"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_tickets(n_rows: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    templates = {
        "billing": [
            "double charged on my card for last month invoice",
            "need gst invoice for annual subscription renewal",
            "refund pending for cancelled order for several days",
            "upi payment failed but amount debited from bank",
            "plan upgrade proration looks incorrect on statement",
        ],
        "technical": [
            "app crashes on startup after latest update",
            "502 bad gateway error while exporting reports",
            "webhook deliveries timing out intermittently",
            "cannot sync offline notes on android device",
            "api rate limit returning 429 on normal traffic",
        ],
        "account": [
            "locked out after enabling two factor authentication",
            "password reset email never arrived in inbox",
            "need to transfer workspace ownership to another admin",
            "requesting account deletion and data export",
            "sso login failing for new team members",
        ],
        "feature_request": [
            "please add dark mode to desktop dashboard",
            "support bulk csv import for customer tags",
            "allow custom sla alerts on slack channels",
            "add regional language ui support for agents",
            "export audit logs directly to s3 bucket",
        ],
    }

    channels = ["email", "chat", "portal", "phone"]
    regions = ["bengaluru", "hyderabad", "mumbai", "chennai", "delhi"]
    categories = list(templates.keys())
    priorities = ["low", "medium", "high", "urgent"]

    cat_probs = [0.26, 0.30, 0.24, 0.20]
    prio_probs = [0.25, 0.38, 0.25, 0.12]

    rows = []
    for i in range(n_rows):
        cat = str(rng.choice(categories, p=cat_probs))
        prio = str(rng.choice(priorities, p=prio_probs))
        base = str(rng.choice(templates[cat]))
        channel = str(rng.choice(channels))
        region = str(rng.choice(regions))
        text = f"  {base} via {channel} from {region} [ref-{i + 1:04d}]  "
        rows.append({"text": text, "category": cat, "priority": prio})

    dup_rows = rows[:12].copy()
    return pd.DataFrame(rows + dup_rows)


def main() -> None:
    source_name = (
        "Synthetic customer support ticket dataset "
        "(600 unique tickets + 12 duplicates; swap with public CSV/HF dataset)"
    )
    df = build_tickets(n_rows=600, seed=42)

    raw_rows = len(df)
    df["text"] = (
        df["text"]
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    df = df[df["text"].str.len() > 0].copy()
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    cleaned_rows = len(df)

    assert cleaned_rows >= 500, f"Expected >= 500 cleaned rows, got {cleaned_rows}"

    cat_counts = df["category"].value_counts().to_dict()
    prio_counts = df["priority"].value_counts().to_dict()

    combo = df["category"] + "__" + df["priority"]
    strat_target = combo if (combo.value_counts() >= 3).all() else df["category"]

    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=42, stratify=strat_target
    )

    temp_combo = temp_df["category"] + "__" + temp_df["priority"]
    temp_target = (
        temp_combo if (temp_combo.value_counts() >= 2).all() else temp_df["category"]
    )

    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_target
    )

    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    readme_section = (
        "## Dataset: Customer Support Ticket Classifier\n"
        "- **Branch:** `feature/ticket-classifier`\n"
        f"- **Source:** {source_name}\n"
        "- **Cleaning:** Lowercased, collapsed whitespace, trimmed, removed empty/duplicate rows "
        f"(`raw={raw_rows}`, `duplicates_removed={raw_rows - cleaned_rows}`, `cleaned={cleaned_rows}`).\n"
        f"- **Splits (70/15/15 stratified):** Train `{len(train_df)}`, Validation `{len(val_df)}`, Test `{len(test_df)}`.\n"
        f"- **Category distribution:** `{cat_counts}`\n"
        f"- **Priority distribution:** `{prio_counts}`\n"
    )

    (BASE_DIR / "task1_dataset_summary.txt").write_text(readme_section, encoding="utf-8")
    (BASE_DIR / "README_ticket_classifier.md").write_text(readme_section, encoding="utf-8")

    print(readme_section)
    print("Saved files:")
    print(" -", BASE_DIR / "README_ticket_classifier.md")
    print(" -", BASE_DIR / "task1_dataset_summary.txt")
    print(" -", OUT_DIR / "train.csv")
    print(" -", OUT_DIR / "val.csv")
    print(" -", OUT_DIR / "test.csv")


if __name__ == "__main__":
    main()