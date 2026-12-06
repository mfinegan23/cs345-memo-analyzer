# Customer Call Reviewer

CS 345 semester project (Wake Forest). A support manager uploads or records a customer call. The app transcribes it (Azure AI Speech), redacts personal information and analyzes tone (Azure AI Language), flags the call for escalation with reasons, and reads a short summary aloud (neural text-to-speech). Every call is traced and measured in Azure Application Insights.

Live app: `https://cs345-speech-maxfin.azurewebsites.net`

## Architecture

```
browser (record / upload)
   |  POST /process (audio)
   v
Flask on App Service (gunicorn)
   1. ffmpeg -> 16 kHz mono WAV
   2. stage.speech_to_text      Azure AI Speech, continuous recognition   (raw transcript stays in memory)
   3. stage.language_analysis   Azure AI Language
        stage.pii_redaction     PII detection first
        sentiment, key phrases, entities on the REDACTED text only
        escalation rules -> flagged + reasons
   4. stage.text_to_speech      Azure neural TTS (en-US-JennyNeural / Guy / Aria), MP3 base64
   5. metrics, spans, event -> Azure Application Insights (OpenTelemetry)
```

Region: everything is in `northcentralus` because the Azure for Students policy only allows canadacentral, northcentralus, swedencentral, belgiumcentral and denmarkeast (the handout uses eastus). The App Service plan is in `swedencentral` because the F1 quota was 0 in northcentralus and canadacentral on this subscription; the plan can be in a different region from the AI resources.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Single-page frontend (recorder, upload, results) |
| POST | `/process` | Main endpoint. Form field `audio` (+ optional `voice`: jenny, guy, aria). Returns the redacted transcript, sentiment per sentence, key phrases, entities, PII summary, `escalation {flagged, reasons}`, `summary_text`, `audio_base64`. 415 for unsupported or undecodable audio, 422 when no speech is found. |
| POST | `/analyze` | JSON `{text}`. Same analysis as `/process` without audio. Returns redacted text only. |
| POST | `/transcribe` | Internal and test only. Returns the RAW transcript and word timings. Deployed: needs header `X-Internal-Token`. Locally: loopback only. |
| GET | `/telemetry-summary` | Session averages, flagged share, flag reasons, p95 latency, per-call metrics (no transcript text). |

## Escalation rules

A call is flagged when any rule fires (the reasons are listed in the response):

1. `overall_negative`: overall sentiment is negative.
2. `multiple_negative_sentences`: at least `NEG_SENTENCE_COUNT` (2) sentences have a negative score of at least `NEG_SENTENCE_THRESHOLD` (0.80).
3. `escalation_phrase`: the text contains a phrase such as "cancel my account", "speak to a manager" or "lawyer".

## Data handling

Nothing is stored permanently. Uploaded audio is a temp file deleted after each request. Only the redacted transcript and metrics are kept in an in-memory session log (lost on restart). PII detection runs before every other analysis. The raw transcript never appears in responses from `/process` or `/analyze`, logs, spans, metrics or exception messages (exceptions are recorded by type name only).

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg            # macOS
cp .env.example .env           # then fill in your own values; never commit .env
python app.py                  # http://127.0.0.1:5001  (port 5000 is used by AirPlay on macOS)
```

## Provision Azure resources (Part A)

```bash
az login
az group create --name cs345-speech-rg --location northcentralus
az cognitiveservices account create --name cs345-speech --resource-group cs345-speech-rg \
  --kind SpeechServices --sku F0 --location northcentralus --yes
az cognitiveservices account create --name cs345-language --resource-group cs345-speech-rg \
  --kind TextAnalytics --sku F0 --location northcentralus --yes
az monitor log-analytics workspace create --resource-group cs345-speech-rg \
  --workspace-name cs345-logs --location northcentralus
az monitor app-insights component create --app cs345-insights --location northcentralus \
  --resource-group cs345-speech-rg \
  --workspace "$(az monitor log-analytics workspace show -g cs345-speech-rg -n cs345-logs --query id -o tsv)"
```

Keys and the connection string go in `.env` locally (see `.env.example`) and in App Service Application Settings when deployed (`scripts/set_app_settings.sh`).

## Deploy (Part F)

`az webapp up` is deprecated in current Azure CLI versions, so deployment uses `webapp create` and `webapp deploy` with a zip of the committed files (`git archive` includes only tracked files, so `.env` is never uploaded).

```bash
az appservice plan create --name cs345-speech-plan --resource-group cs345-speech-rg \
  --sku F1 --is-linux --location swedencentral
az webapp create --resource-group cs345-speech-rg --plan cs345-speech-plan \
  --name cs345-speech-maxfin --runtime "PYTHON:3.12"
az webapp config set --resource-group cs345-speech-rg --name cs345-speech-maxfin --startup-file "startup.sh"
scripts/set_app_settings.sh cs345-speech-maxfin      # copies .env into App Settings, prints no values
git archive --format=zip -o /tmp/deploy.zip HEAD
az webapp deploy --resource-group cs345-speech-rg --name cs345-speech-maxfin --src-path /tmp/deploy.zip --type zip
```

To redeploy after a change: commit, then rerun the last two commands.

**Scaling up for grading.** The free F1 plan has a 60 CPU-minute daily quota, and `startup.sh` reinstalls ffmpeg at every start, so the plan was scaled up to Basic B1 (about $13.14 per month, roughly $3 of credit for a week) with Always On, so the site cannot go down on the quota or idle out:

```bash
az appservice plan update --name cs345-speech-plan --resource-group cs345-speech-rg --sku B1
az webapp config set --resource-group cs345-speech-rg --name cs345-speech-maxfin --always-on true
```

After grading, scale back down (`--sku F1`; Always On is not available on F1) or delete the resource group.

`startup.sh` installs ffmpeg (not included in the App Service Python image) and starts gunicorn.

## Observability (Part G)

`telemetry.py` initializes Azure Monitor before Flask or any Azure SDK is imported. Per call it emits:

- Spans under `pipeline.process`: `stage.speech_to_text`, `stage.language_analysis` (with nested `stage.pii_redaction`), `stage.text_to_speech`.
- Metrics: `stt_confidence`, `stt_duration_seconds`, `stt_word_count`, `language_entity_count`, `language_keyphrase_count`, `language_sentiment`, `tts_char_count`, `stage_stt_ms`, `stage_language_ms`, `stage_tts_ms`, plus product metrics `call_flagged` (domain metric, histogram with a `flag_reason` attribute so its average is the share flagged), `pii_redacted_count`, `stage_pii_ms` and `language_text_chars`.
- A `pipeline_completed` or `pipeline_error` event as attributes on the request span.
- Alert rule `low-stt-confidence` (average `stt_confidence` below 0.8 over 5 minutes).

KQL used for the report is in `queries.kql`.

## Part I extensions

**Track 1: escalation flagging and PII redaction.** Rules above; PII categories redacted: person, phone number, email, address, credit card number. "manager" is not redacted because only these categories are requested.

**Track 2: cost model.** `cost_model.py` projects the monthly cost of 1,000 calls per day after free tiers, from per-call averages measured with KQL (`stt_duration_seconds`, `tts_char_count`, `language_text_chars`) and unit prices from the Azure pricing calculator. Speech and Language run on their F0 free tiers; the App Service plan started on F1 and is Basic B1 with Always On for grading (about $13.14 per month).

## Tests

Five scripted recordings with invented customers (555-01xx phones, example.com emails): (1) calm shipping question, not flagged; (2) angry refund and manager demand, flagged; (3) billing question with phone and email read aloud, not flagged, PII redacted; (4) frustrated then happy, not flagged; (5) home address and card last four, then threat to cancel, flagged, PII redacted.

## Known limits

- Synchronous Language calls reject documents over about 5,120 characters (roughly 5 to 6 minutes of speech). Longer calls would need chunking.
- The language is not auto-detected. Speech is configured with one candidate language, so the `language` field reports the requested language (`en-US`, or the `en-GB` hint on a Part H retry), not one chosen by the service.
- Speech F0 allows one concurrent recognition. App Service F1 has 60 CPU-minutes per day, which is why the plan is Basic B1 for grading.
- On F1 the app idles when unused and the first request after idle can take a minute or more while the container restarts and reinstalls ffmpeg. On B1 with Always On it does not idle, but a restart still reinstalls ffmpeg.
- The in-memory session log (`/telemetry-summary`) resets on restart; Application Insights keeps the history.

## Part H, Option 2: confidence-aware retry pipeline (extra credit)

`confidence.py` adds four things to `/process`, with no extra Azure services or cost:

1. **Word-level flagging.** Any word with a confidence below `WORD_CONF_THRESHOLD` (0.70) is located in the *redacted* transcript and highlighted in the UI (`mark.lowconf`). Spoken digits and masked details cannot be aligned to display text, so they are counted but not highlighted. Highlighted words always come from the redacted text.
2. **Automatic retry.** If the overall confidence is below `STT_RETRY_THRESHOLD` (0.85), the audio is re-submitted to Azure Speech with another language hint (`STT_RETRY_LANGUAGES`, default `en-GB`). The higher-confidence transcript is kept; a failed retry keeps the first result. The response includes `stt_retry` (languages, confidences, gain) and the UI explains what happened.
3. **SQLite log.** Every call writes its confidence scores and retry decision to a local SQLite database (`STT_DB_PATH`, default: the OS temp dir, so it resets when the container restarts). Tables: `calls`, `attempts`, `word_scores`. Only numbers and language codes are stored, never text.
4. **`GET /stats`.** Aggregates across all transcriptions in the session: counts, retry rate, retries that improved, average gain, average/min/max confidence, share of low-confidence words and final-language counts. Also shown by the "Show session stats" button.

Retries double the speech-to-text time and Speech quota for a retried call. Switch them off with the App Setting `STT_RETRY=0` (word highlighting and the log stay on). Offline tests: `python3 test_confidence.py`.
