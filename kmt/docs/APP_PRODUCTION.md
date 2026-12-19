# Summit AI app deployment

Summit provides a plain HTTP API suitable for a mobile or web app behind a reverse proxy. It does not provide HTTPS, public authentication, or a managed database by itself.

## Required deployment settings

1. Place the local Qwen model directory in `./models/Qwen3-0.6B-Base`.
2. Copy `.env.example` to `.env` and set `KMT_API_KEY` to a random secret.
3. Set `SUMMIT_CORS_ORIGIN` to the exact app origin, or leave it empty to disable browser CORS.
4. Put TLS termination in front of the container with Caddy, nginx, or a cloud load balancer.
5. Do not expose the container directly to the public internet.

Start:

```powershell
cd kmt
Copy-Item .env.example .env
# Edit .env, especially KMT_API_KEY and SUMMIT_MODELS_DIR.
docker compose up --build -d
```

Check:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
Invoke-RestMethod http://127.0.0.1:8080/ready
```

## API contract

All JSON requests require `Content-Type: application/json`.

Protected endpoints require:

```text
Authorization: Bearer <KMT_API_KEY>
```

### Chat

```http
POST /v1/chat
Authorization: Bearer <key>
Content-Type: application/json

{
  "text": "How should I manage cassava pests?",
  "session": "phone-123",
  "task": "ask"
}
```

Response fields include `reply`, `task`, `session`, `source`, and, for agriculture guidance, `safety`.

### Chat with an image

```http
POST /v1/chat
Authorization: Bearer <key>
Content-Type: application/json

{
  "text": "Describe visible leaf damage and possible causes.",
  "image": "<base64 JPEG or PNG>",
  "session": "phone-123",
  "max_tokens": 256
}
```

HTTP images must be base64. A local file path is accepted only by the local CLI vision command.

### Dedicated vision endpoint

```http
POST /v1/vision
Authorization: Bearer <key>
Content-Type: application/json

{
  "text": "Identify the crop and visible plant symptoms.",
  "image": "<base64 JPEG or PNG>",
  "max_tokens": 256
}
```

Without `SUMMIT_VISION_MODEL`, the endpoint returns `503` and chat remains usable. A vision response is observational and is never an agricultural diagnosis.

### Translation and language ID

```text
POST /v1/translate
POST /v1/identify
POST /v1/correct
```

Corrections are reviewed and not applied until `--accept-corrections` is explicitly enabled.

## Vision model setup

The vision checkpoint must be downloaded locally and mounted inside `/models`. The server loads only local files.

```text
/models/
  Qwen3-0.6B-Base/
  Qwen-Vision-Checkpoint/
```

Set:

```text
SUMMIT_VISION_MODEL=/models/Qwen-Vision-Checkpoint
```

The vision model must support `AutoProcessor` and a Transformers image-text/vision-to-sequence model class available in the installed version. Pillow and the model's runtime dependencies must be installed. Do not use a checkpoint that has no published model card, license, or appropriate local deployment terms.

## Agriculture safety

Agricultural answers are intentionally conservative:

- They do not confirm a pest or disease diagnosis from text alone.
- Pesticide and fertilizer recommendations require local extension verification.
- Vision observations must be confirmed by a trained agronomist.
- The app should show that the advice is general and not a substitute for field inspection.

## Production checklist

- Use TLS and an authenticated API key.
- Restrict CORS to an exact app origin.
- Run one container per core or behind a load balancer.
- Monitor `/health`, `/ready`, `/metrics`, 4xx/5xx rates, and memory use.
- Keep model and adapter files read-only and outside public web paths.
- Back up `memory/pending_corrections.jsonl` and `memory/` according to your privacy policy.
- Add native-speaker review for Krio, Mende, and Temne translation quality.
- Add crop/agronomy review for Sierra Leone conditions before diagnosing real fields.
- Do not enable `--accept-corrections` automatically for public users.
- Add request logging for privacy-safe metadata only; never log raw text, images, API keys, or sessions.
