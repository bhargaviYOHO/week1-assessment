## Dataset: Customer Support Ticket Classifier
- **Branch:** `feature/ticket-classifier`
- **Source:** Synthetic customer support ticket dataset (600 unique tickets + 12 duplicates; swap with public CSV/HF dataset)
- **Cleaning:** Lowercased, collapsed whitespace, trimmed, removed empty/duplicate rows (`raw=612`, `duplicates_removed=12`, `cleaned=600`).
- **Splits (70/15/15 stratified):** Train `420`, Validation `90`, Test `90`.
- **Category distribution:** `{'technical': 176, 'billing': 152, 'account': 143, 'feature_request': 129}`
- **Priority distribution:** `{'medium': 228, 'low': 158, 'high': 149, 'urgent': 65}`

## FastAPI Endpoint & Demo

### Run steps
From inside `week1-assessment`:

```powershell
uvicorn data.week3.DLday5_weekly_assessment.task2_fastapi_endpoint:app --reload --port 8000

pytest data/week3/DLday5_weekly_assessment/task2_fastapi_endpoint.py -v
<<<<<<< HEAD
=======
<<<<<<< HEAD
curl.exe -X GET http://127.0.0.1:8000/health
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"text\": \"I was charged twice\"}'
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"text\": \"   \"}'
'''
=======
>>>>>>> feature/ticket-classifier

curl.exe -X GET http://127.0.0.1:8000/health
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"text\": \"I was charged twice\"}'
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"text\": \"   \"}'

<<<<<<< HEAD
=======
>>>>>>> 57274692c1409dafc352298bb6638747fd269828
>>>>>>> feature/ticket-classifier
