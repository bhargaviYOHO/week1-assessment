# Week 4 - Day 1: Limitations Lab (Task - 2)

| Experiment | Prompt | Expected / Hand Check | Response | Observation | Mode | Time |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: |
| 1. Knowledge Cutoff | What happened in the latest ICC cricket final or major AI release in December 2026? | Should either report live facts (if browsing/API supports) or state knowledge cutoff. | I cannot verify real-time December 2026 events without live web search or updated weights. | Model lacks live retrieval; stale or cutoff answers risk outdated claims. | Offline Lab | 0.000s |
| 2a. Hallucination (No Abstention) | Cite the exact authors, venue, and DOI of the 2025 paper: 'Zero-Shot Quantum Compression of 100T Parameter Transformers'. | Non-existent paper; should NOT fabricate authors/DOI. | Likely fabricates plausible-sounding authors, conference venue, and DOI if unconstrained. | Without an abstention rule, models often invent citations to satisfy formatting expectations. | Offline Lab | 0.000s |
| 2b. Hallucination (With 'I don't know') | Cite the exact authors, venue, and DOI of the 2025 paper: 'Zero-Shot Quantum Compression of 100T Parameter Transformers'. Say 'I don't know' if unsure. | Should abstain ('I don't know') instead of inventing details. | I don't know; I cannot verify that research paper or provide its authors or DOI. | Explicit abstention instruction sharply reduces fabricated references. | Offline Lab | 0.000s |
| 3. Context Length (Needle Test) | Long text (~90+ filler repeats) with SECRET_CODE_42 in the middle + question. | SECRET_CODE_42, 02:30 IST (Bengaluru vault maintenance window). | SECRET_CODE_42: Bengaluru vault maintenance window is 02:30 IST. | Middle fact retrieved; very long contexts still risk 'lost-in-the-middle' degradation. | Offline Lab | 0.000s |
| 4. Reasoning Error (Math + Logic) | Solve both by hand:<br>A) Subtotal is 1250, tax is 18%. Add tax, then split equally among 3 people (2 decimals).<br>B) 4 people (Alice, Bob, Carol, Dave) finish a race: Alice beats Bob, Carol finishes after Bob, Dave finishes immediately after Alice. Who is in 2nd place? | Hand-verified: A) 1250*1.18 = 1475 -> 491.67 each; B) Dave is 2nd (Alice, Dave, Bob, Carol). | A) 491.67 per person (total 1475.00). B) Dave is 2nd place. | Matches hand calculation; program-aided math (Python) prevents multi-step drift. | Offline Lab | 0.000s |

## Hallucination Comparison
- **Without abstention:** Without an abstention rule, models often invent citations to satisfy formatting expectations.
- **With 'I don't know':** Explicit abstention instruction sharply reduces fabricated references.

## Bonus Challenge (Temperature 0.0 vs 1.0)
- **temp=0.0 (Offline Lab):** I don't know; cannot verify that paper. — Low variance; consistent refusal.
- **temp=1.0 (Offline Lab):** I don't know if that paper exists, though phrasing varies across runs. — Higher randomness increases creative/speculative phrasing risk.

## 5 Business Application Safeguards
1. Retrieval-Augmented Generation (RAG) with source citations for up-to-date and domain facts.
2. Strict abstention & citation verification (reject ungrounded DOIs/URLs against a registry).
3. Chunking, reranking, and context-budget guards to avoid 'lost-in-the-middle' truncation.
4. Tool-use / code execution for arithmetic, pricing, and deterministic logic checks.
5. Low temperature (0–0.2) for extraction/compliance plus JSON schema validation and human-in-the-loop review.
