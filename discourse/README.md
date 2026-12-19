# Layer 2 & 3: ASR, discourse and recipe state (Person 2)

Runs inside the Fargate worker right after Layer 1 writes `manifest.json`.
Writes `artifacts/{video_id}/utterances.json` and `artifacts/{video_id}/recipe_state.json`.
Status goes `READY -> TRANSCRIBING -> DISCOURSE -> STATE_DONE` (or `FAILED`).

| File | Does |
|---|---|
| `asr.py` | Transcribe jobs (hi-IN + en-IN, custom vocab, speaker labels), chunk offset, overlap dedupe, normalizer, speaker pick, utterance segmentation, pause checkpoints |
| `agent.py` | Strands agents: discourse (structured output) then routing (tools), batches of 8, retry + fallback model + deterministic fallback |
| `state.py` | Deterministic recipe mutations + `@tool` wrappers. Blocklist, backtrack diffs, audit log |
| `schemas.py` | Pydantic contract for both JSON files. Person 3: import these |
| `pipeline.py` | Orchestration, idempotent on `recipe_state.json` |

## Config (env vars, nothing account-specific is hardcoded)

| Var | Needed | Notes |
|---|---|---|
| `AWS_REGION` | yes | |
| `S3_BUCKET` | yes | default `andaaz-se` |
| `ASR_BACKEND` | no | `transcribe` (default) or `sarvam` |
| `SARVAM_API_KEY` | if sarvam | |
| `SARVAM_MODE` | no | default `translit` (romanized Hinglish). `codemix` returns Devanagari for Hindi words |
| `SARVAM_MODEL` / `SARVAM_LANGUAGE` | no | defaults `saaras:v4` / `hi-IN` |
| `LLM_PROVIDER` | no | `bedrock` (default) or `gemini` |
| `GEMINI_API_KEY` | if gemini | |
| `GEMINI_MODEL_ID` / `GEMINI_FALLBACK_MODEL_ID` | no | defaults `gemini-2.5-flash` / `gemini-2.5-flash-lite` |
| `LLM_BATCH` | no | utterances per LLM turn, default `16` (3x faster than 8 on a real 5 min video, same quality) |
| `BEDROCK_MODEL_ID` | if bedrock | Nova 2 Lite model or inference profile id in this account |
| `BEDROCK_FALLBACK_MODEL_ID` | no | Claude Sonnet 4.6 id, used when Nova fails twice |
| `TRANSCRIBE_VOCAB_PREFIX` | no | default `andaaz` |
| `TRANSCRIBE_DIARIZATION` | no | `0` turns speaker labels off if the account/region rejects them with multi-language |
| `RUN_LAYER2` | no | `0` makes the worker stop after Layer 1 |

## IAM for the ECS task role

- `transcribe:StartTranscriptionJob`, `GetTranscriptionJob`, `DeleteTranscriptionJob`, `CreateVocabulary`, `GetVocabulary`
- `bedrock:InvokeModel`, `bedrock:InvokeModelWithResponseStream` on the Nova and Claude models / inference profiles
- `s3:GetObject`, `s3:PutObject`, `s3:ListBucket` on the bucket (Transcribe reads the WAVs and writes its JSON with the caller's permissions)
- Bedrock model access for Nova and Claude must be enabled in the console first.

## Tests

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-dev.txt -r media/requirements-media.txt
.venv/bin/python -m pytest -q discourse/tests services/tests
```

Offline tests use moto (S3 emulator), botocore `Stubber` (validates every Transcribe request
against the real API model) and the real Strands agent loop with scripted LLM replies.

Live, once credentials exist:

```
RUN_LIVE_AWS=1 AWS_REGION=... BEDROCK_MODEL_ID=... .venv/bin/python -m pytest -q discourse/tests/test_live.py -s
LIVE_VIDEO_ID=vid_xxx RUN_LIVE_AWS=1 ...   # also runs the full pipeline on an uploaded video
```

Without Transcribe/Bedrock access, use Sarvam + Gemini (keys in a gitignored `.env`):

```
set -a; . ./.env; set +a     # ASR_BACKEND=sarvam LLM_PROVIDER=gemini ...
RUN_LIVE_AWS=1 .venv/bin/python -m pytest -q discourse/tests/test_live.py -k p0 -s   # agent on Gemini
RUN_LIVE_SARVAM=1 .venv/bin/python -m pytest -q discourse/tests/test_sarvam.py -k live -s
```

Sarvam outputs are cached per chunk in `artifacts/{vid}/sarvam/`, so reruns are free.

## Not verified yet (needs the new AWS account)

- Speaker labels together with multi-language identification (docs do not confirm).
- Whether the hi-IN Devanagari vocabulary is accepted (if it fails, jobs run without it).
- Exact Bedrock model ids and how well Nova follows the routing prompt.
- Replace the hand-made Transcribe JSON in tests with one real output.
