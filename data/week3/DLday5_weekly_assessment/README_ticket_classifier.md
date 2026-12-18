## Dataset: Customer Support Ticket Classifier
- **Branch:** `feature/ticket-classifier`
- **Source:** Synthetic customer support ticket dataset (600 unique tickets + 12 duplicates; swap with public CSV/HF dataset)
- **Cleaning:** Lowercased, collapsed whitespace, trimmed, removed empty/duplicate rows (`raw=612`, `duplicates_removed=12`, `cleaned=600`).
- **Splits (70/15/15 stratified):** Train `420`, Validation `90`, Test `90`.
- **Category distribution:** `{'technical': 176, 'billing': 152, 'account': 143, 'feature_request': 129}`
- **Priority distribution:** `{'medium': 228, 'low': 158, 'high': 149, 'urgent': 65}`
