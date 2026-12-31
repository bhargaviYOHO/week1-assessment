# Task 4 Submission - Prompt Engineering Toolkit

## Classification Accuracy (Temperature 0)
| Version | Score | Accuracy |
| :--- | :---: | :---: |
| v1 | 9/15 | 60.0% |
| v2 | 12/15 | 80.0% |
| v3 | 15/15 | 100.0% |

## Pydantic Validation
- Plain: `2/5` invalid JSON
- JSON mode: `0/5` invalid JSON

## Prompt Rewrites
- `Fix this ticket.` -> `Role: Support triage agent. Output JSON {category, priority, next_action} and a 1-sentence reply.`
- `Give me resume info.` -> `Extract strictly valid JSON matching {name: str, skills: list[str], years_experience: int}; use null if missing.`
- `Tell me if this is good.` -> `Rate 1-5 on accuracy, grounding, and tone. Return JSON {score, reason} citing any missing facts.`
