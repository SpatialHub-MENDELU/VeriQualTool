# Model configurations

One file here is one model, fully specified: which endpoint, which model id, how
much it may write, how the route is pinned. Choosing a model for a run means
naming one of these files.

```bash
python3 code_interviews.py --transcripts prepared_cz --out coded_cz --profile gemini-3.1-pro
```

The name is the file's stem — `gemini-3.1-pro`, not `gemini-3.1-pro.json` and
not a path — and it is what the run manifest records, so a coding can be traced
back to the exact configuration that produced it.

---

## Choosing one

| If you want | Use | You need |
|---|---|---|
| The primary path, on a dedicated Google account | `gemini-vertex-pro` | a GCP project with Vertex AI enabled, and `pip install -r requirements-vertex.txt` |
| Gemini without a GCP project | `gemini-3.1-pro` | `GEMINI_API_KEY` |
| A cheap cross-check before spending on the primary | `openrouter-gemma-4-31b` (the benchmark screen's model, now at fp8) or `openrouter-deepseek-v4-flash` | `OPENROUTER_API_KEY` |
| Claude, paid from a Max or Team plan's monthly API credits | `anthropic-claude-opus-5`, or `anthropic-claude-sonnet-5-5` at 40% of its price | `ANTHROPIC_API_KEY` from the Console organisation the plan is linked to |
| A local model, no API at all | write one — *Writing a new one*, below | a server on localhost (Ollama, vLLM) |

Run one interview on the cheap config first. It costs cents and it catches a
badly marked transcript, a wrong speaker label or an unreadable `.docx` before
the primary model is asked to read the whole corpus.

List what is here:

```bash
ls model_configs/*.json
```

---

## Every key

A config is flat JSON. Every key is optional, and anything absent takes the
default in the table; a shipped config always names its `provider` and `model`. A key not in this table is a
**failure**, not a comment — `selfcheck.py` rejects the file and names the key,
because a misspelled `max_token` that is silently ignored is a config that
quietly did something other than what it says.

To write a genuine comment, prefix the key with `_`. Keys beginning `_` are
dropped on load and are never sent anywhere, which is how the shipped configs
carry the reasoning behind their own numbers.

| key | default | read by | what it decides |
|---|---|---|---|
| `provider` | `gemini` | all | `gemini`, `openrouter`, `openai`, `openai-compatible`, `ollama`, `vllm` |
| `model` | `gemini-3.1-pro-preview` | all | the model id **as the endpoint spells it** (`openai/gpt-oss-120b`, not `gpt-oss-120b`) |
| `base_url` | per provider | all | the endpoint. `$VARS` are expanded from the environment |
| `api_key_env` | `GEMINI_API_KEY` / `OPENROUTER_API_KEY` / `OPENAI_API_KEY` | all | the **name** of the variable holding the key. Never the key itself |
| `auth_mode` | `api_key` | all (gemini only) | `api_key`, `bearer`, or `google_adc` for Vertex |
| `structured` | `schema` | all (OpenAI-family only) | `schema`, `json_object` or `prompted` — what the endpoint can be *asked* to return |
| `max_tokens` | `65536` | stage 1 | output cap per request. A ceiling, not a charge |
| `thinking_budget` | `0` | stage 1 (gemini only) | reasoning tokens. `0` asks for none, `-1` lets the model decide. **Deprecated by Google**: models after the 3.x line return 400 for it |
| `thinking_level` | *(none)* | stage 1 (gemini only) | `minimal`, `low`, `medium` or `high` — the replacement for `thinking_budget`, and never sent with it. Which levels a model takes varies; a refused one falls back to the model default. Newer Gemini models also reject `temperature` and `top_p`, so a config for one sets both to `null` |
| `max_continuations` | `6` | stage 1 | how many times a truncated reply may be continued |
| `sleep` | `2.0` | stage 1 | seconds between interviews, for a per-minute quota |
| `seed` | *(none)* | stages 1, 4 | where the endpoint honours one. Advisory: many hosts ignore it |
| `top_p` | `1` | stages 1, 4, −1 | see **Sampling** below |
| `temperature` | `0` | stages 1, 4, −1 | see **Sampling** below |
| `timeout` | `600` | all | seconds per request |
| `context` | *(asked of the endpoint)* | stage 1 | input window, **only** for an endpoint that publishes none — Vertex AI. See **The context guard** |
| `extra_body` | *(none)* | stages 1, 4 (OpenAI-family only) | provider-specific body keys — OpenRouter routing lives here |
| `extra_headers` | *(none)* | stages 1, 4 (OpenAI-family only) | provider-specific headers |

Stage 1 is the coding run, stage 4 the Results synthesis, stage −1 the guide
normaliser. All three read the same file through one resolver, so a config that
works for coding works for writing up.

### Sampling: three values, not two

`top_p` and `temperature` each have **three** states, and the middle one matters:

| in the file | means |
|---|---|
| `"top_p": 0.9` | send `0.9` |
| `"top_p": null` | **send no `top_p` key at all** |
| *(absent)* | send the pipeline default (`1` for `top_p`, `0` for `temperature`) |

`null` is not zero. Some models reject `temperature` and `top_p` together and
fail the request; others accept the key, discard it, and leave the run manifest
claiming a determinism the run never had. `null` says *the pipeline did not set
the sampling*, and the manifest records that instead.

Ten shipped configs use it, among them every Claude config and
`openrouter-gpt-6-astra`.

### The context guard

Before each interview is sent, stage 1 checks that it fits the model's input
window. This is not a nicety: a transcript truncated on the way IN is the only
failure this pipeline cannot see afterwards. The model codes what it was given,
the findings look ordinary, and every quotation from the missing tail then fails
verification exactly as a fabrication would — so the run reports a bad model when
what actually happened is that half the transcript never arrived.

The window is read from the endpoint (`inputTokenLimit`). Vertex AI's publisher
endpoint serves the model but publishes no metadata document, so a Vertex config
declares `"context"` itself. If neither answers, stage 1 prints that the guard is
off and continues — it never invents a limit.

### Keys, and why none of them is in here

`api_key_env` names an environment variable. The value never appears in this
folder, because these files are meant to be committed and cited beside the
interview guide, and a key in a repository is a key that has been published.

The simplest place for the value is `api_keys.env` in the project root, one
`NAME=value` per line. `analyze.py` reads it on every run, so a key is set once
rather than in every new terminal; `.gitignore` covers it, and
`api_keys.example.env` is the committed template. A variable set in the
terminal wins over the file:

```bash
export GEMINI_API_KEY=...          # macOS / Linux
$env:GEMINI_API_KEY = "..."        # Windows PowerShell
```

`python3 analyze.py models` lists every config here and whether its key is found.

---

## The Vertex AI path

`gemini-vertex-pro` is the primary configuration: Gemini Pro on a dedicated
Google Cloud project, which has its own quota, its own billing and data-handling
terms a personal API key does not carry. Setup happens once, outside this
repository:

```bash
pip install -r requirements-vertex.txt
gcloud auth application-default login
export VERTEX_PROJECT=your-project-id          # macOS / Linux
export VERTEX_LOCATION=europe-west1
```

`VERTEX_PROJECT` and `VERTEX_LOCATION` can go in `api_keys.env` instead, like a key.

```powershell
pip install -r requirements-vertex.txt
gcloud auth application-default login
$env:VERTEX_PROJECT = "your-project-id"        # Windows PowerShell
$env:VERTEX_LOCATION = "europe-west1"
```

Then:

```bash
python3 code_interviews.py --check-profiles
```

which reports whether the two variables resolve and whether credentials are
present, without making a paid call.

No key is stored anywhere. `auth_mode: "google_adc"` fetches a short-lived OAuth
token and renews it when it is within five minutes of expiring — Google's tokens
last about an hour and a nineteen-interview run does not, so a run without the
renewal codes the first twelve interviews and then fails with a 401.

The base URL names the two variables rather than a project id, which is what
lets this file be committed. If either is unset, loading the config fails and
says which one.

`gemini-3.1-pro` is the documented fallback for anyone without a GCP
project; it needs only `GEMINI_API_KEY`.

## Two worked examples

### Gemini, on an API key

```json
{
  "_comment": "Gemini Pro on a personal API key.",
  "_thinking": "0 asks for no thinking; pro models generally refuse and the run falls back to dynamic, recording that it did.",
  "provider": "gemini",
  "model": "gemini-3.1-pro-preview",
  "api_key_env": "GEMINI_API_KEY",
  "max_tokens": 65536,
  "thinking_budget": 0,
  "max_continuations": 6
}
```

### OpenRouter, with the route pinned

```json
{
  "_routing": "An aggregator routes one model id to many hosts at different numerical precisions. Results that mix fp4 and bf16 are not one measurement, so the host and the quantisation are pinned and allow_fallbacks is false: if this host is unavailable the run FAILS rather than quietly producing a coding at another precision.",
  "provider": "openrouter",
  "model": "google/gemma-4-31b-it",
  "api_key_env": "OPENROUTER_API_KEY",
  "max_tokens": 16384,
  "max_continuations": 8,
  "seed": 1,
  "extra_body": {
    "provider": {
      "order": ["DeepInfra"],
      "allow_fallbacks": false,
      "quantizations": ["fp8"]
    }
  }
}
```

Pinning matters more than it looks. A Bologna run of this model with no pin was
served by several hosts at once, at different precisions, and the result was not
one measurement of one model. The manifest records which host served each
interview so this is visible afterwards rather than assumed.

---

## Writing a new one

1. Copy the closest shipped file to `model_configs/<your-name>.json`.
2. Change `model` to the id **the endpoint** uses. Getting this wrong gives
   HTTP 404, and `--list-models` prints the ids a key can actually reach.
3. Set `max_tokens` to what the model can return. Too low is the failure mode
   that looks like a model being bad at the task: `gpt-oss-20b` at 16,384 spent
   every token of the cap reasoning and emitted nothing, on every interview.
4. Check it:

```bash
python3 code_interviews.py --check-profiles
```

That reads every file here, verifies each names a provider this build can
construct and a key variable rather than a key, and — for OpenRouter — asks the
live catalogue whether the model id and the pinned route still exist. It makes
no coding call and costs nothing.

5. Run one interview before the corpus:

```bash
python3 code_interviews.py --transcripts prepared_cz --out coded_cz --profile <your-name> --only CZ01
```

### A file in the working directory wins

`--profile ./my-config.json` loads that file. If it shares a name with a shipped
config, the loader says on stderr which one it used — the manifest records only
the name, so a stray copy beside a shipped config is otherwise invisible.

---

## What is not in here

The **study** — the coding frame, the vocabularies, the language — is in
`studies/*/study.json`, never in a model config. A study definition has to stay
portable and free of endpoints and keys; a model config has to be swappable
without touching the research design. Keeping them apart is what makes "the same
corpus, five models" a single command per model.
