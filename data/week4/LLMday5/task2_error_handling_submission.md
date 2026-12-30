| Failure case | Status code | Message |
| :--- | :---: | :--- |
| Missing/invalid API key | 503 | GEMINI_API_KEY is missing or invalid in .env. |
| Missing resume_text and resume_file | 400 | Provide either resume_file or resume_text. |
| Unsupported file extension | 415 | Unsupported file type '.exe'. Allowed: ['.docx', '.md', '.pdf', '.txt']. |
| Resume exceeds token limit | 413 | Resume exceeds maximum token limit (4000 tokens). |
| LLM error / timeout / retry exhausted | 502 | LLM service failed after 2 attempts: ClientError. |
