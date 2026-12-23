# Week 4 - Day 1: Capabilities Lab (Task - 1)

| Task | Prompt | Answer | Rating | Tokens | Time |
| :--- | :--- | :--- | :---: | ---: | ---: |
| Summarisation | Summarise this text in one sentence:<br>Priya flagged that our support bot hits 429 errors during peak hours. Action: request a quota increase by Friday 5 PM. Note: concise specs and async updates help remote teams ship faster. | Remote teams ship faster with concise specs and async updates, while Priya flagged support bot 429 errors needing a quota increase by Friday 5 PM. | 5/5 | 79 | 0.000s |
| Classification | Classify into one label (Billing, Operations, Bug, Sales):<br>Priya flagged that our support bot hits 429 errors during peak hours. Action: request a quota increase by Friday 5 PM. Note: concise specs and async updates help remote teams ship faster. | Operations | 5/5 | 55 | 0.000s |
| Extraction | Extract owner, deadline, blocker, and action as JSON:<br>Priya flagged that our support bot hits 429 errors during peak hours. Action: request a quota increase by Friday 5 PM. Note: concise specs and async updates help remote teams ship faster. | {"owner": "Priya", "deadline": "Friday 5 PM", "blocker": "429 rate limit errors on support bot", "action": "Request quota increase"} | 5/5 | 89 | 0.000s |
| Translation | Translate to Telugu:<br>Priya flagged that our support bot hits 429 errors during peak hours. Action: request a quota increase by Friday 5 PM. Note: concise specs and async updates help remote teams ship faster. | పీక్ అవర్స్‌లో మా సపోర్ట్ బాట్‌కు 429 ఎర్రర్స్ వస్తున్నాయని ప్రియ గుర్తించారు. శుక్రవారం సాయంత్రం 5 గంటలలోపు కోటా పెంపు కోరాలి. క్లుప్తమైన స్పెక్స్ మరియు అసింక్ అప్‌డేట్స్ రిమోట్ టీమ్‌లు వేగంగా పనిచేయడానికి సహాయపడతాయి. | 4/5 | 131 | 0.000s |
| Code Generation | Write a Python function top_k_words(text, k=5) returning (word, count) pairs. | def top_k_words(text: str, k: int = 5) -> list[tuple[str, int]]:<br>    from collections import Counter<br>    words = [w.lower().strip('.,!?') for w in text.split() if w.strip()]<br>    return Counter(words).most_common(k) | 5/5 | 81 | 0.000s |

## Improvements Needed
- **Summarisation** (Offline Lab): Enforce strict word count so it stays crisp across long inputs.
- **Classification** (Offline Lab): Return JSON with both primary and secondary labels plus confidence.
- **Extraction** (Offline Lab): Normalise deadlines to ISO-8601 format with timezone.
- **Translation** (Offline Lab): Keep '429 errors' and 'quota' clearly readable with glossary terms.
- **Code Generation** (Offline Lab): Add docstring, type hints, and regex tokenisation tests.

## Best vs Worst Task (4 Lines)
Best: Summarisation (5/5) because structured constraints and clear fields matched the prompt accurately.
Worst: Translation (4/5) because cross-script technical terms need glossary rules for full consistency.
Using schema validation and domain glossaries reduces output drift in production.
Tracking token counts alongside latency helps pick the right model tier.
