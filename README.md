# Text Analysis Sidecar

FastAPI sidecar for mention extraction and coreference clustering.

## Run

```powershell
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Endpoints

- `GET /health`
- `POST /mentions`
- `POST /coref`

## Example `POST /mentions`

```json
{
  "bookId": 12,
  "chunks": [
    {
      "chunkId": 1001,
      "chapterIndex": 3,
      "text": "Mr. Zerlendi entered the room. His wife followed."
    }
  ]
}
```

## Example `POST /coref`

```json
{
  "bookId": 12,
  "chunks": [
    {
      "chunkId": 1001,
      "chapterIndex": 3,
      "text": "Mr. Zerlendi entered the room. His wife followed."
    }
  ],
  "mentions": [
    {
      "mentionRef": 1,
      "chunkId": 1001,
      "startChar": 0,
      "endChar": 12,
      "text": "Mr. Zerlendi",
      "mentionType": "NAMED",
      "normalizedText": "zerlendi",
      "genderGuess": "MALE"
    },
    {
      "mentionRef": 2,
      "chunkId": 1001,
      "startChar": 32,
      "endChar": 40,
      "text": "His wife",
      "mentionType": "RELATIONAL",
      "normalizedText": "his wife",
      "genderGuess": "FEMALE"
    }
  ]
}
```

