# AI Appointment Scheduling Assistant

A text-based, multi-turn CLI assistant that finds providers, books appointments, and looks up existing appointments by calling the provided mock scheduling API. Python 3.8+, **standard library only** (no `pip install`).

> I completed this within the assigned 3-hour window.

## Setup & run

```bash
# Terminal 1: the provided mock scheduling API
python3 mock-api/server.py            # http://localhost:4010

# Terminal 2: the assistant
export OPENAI_API_KEY="..."           # optional, never committed; read from env only
python3 cli.py                        # add --no-llm for the offline keyword parser
```

Without `OPENAI_API_KEY` (or if the OpenAI call fails) the assistant automatically falls back to a keyword parser, so it still works. Optional: `OPENAI_MODEL` (default `gpt-4o-mini`), `--api-url`, `--mock-scenario api_failure` (sends `X-Mock-Scenario` on every request).

Try: `Which primary care providers are downtown?` · `I want to book a primary care appointment` (phone `555-0101`, DOB `1985-04-12`) · `555-9999 / 1990-01-01` (no match) · `555-0130 / 1978-09-22` (two matches, then zip `70115`) · pick option 3 (the conflict slot) · `I have chest pain, should I wait?`

## Tests / evals

```bash
python3 tests/run_evals.py             # 13 scenarios, offline parser, spawns its own mock on port 4099
python3 tests/run_evals.py --live-llm  # same scenarios with the OpenAI parser (needs OPENAI_API_KEY)
```

Covers provider lookup, happy-path booking, no patient, multiple matches (resolved by zip / unresolved), slot conflict, no availability (+handoff), API outage, medical advice, appointment lookup, declined confirmation, and an ambiguous reply that must not book. Each scenario gets a fresh mock server. Asserts include "no `POST /appointments` before an explicit yes" and the handoff reason sent.

## Architecture: who decides what

| Layer | Owns |
|---|---|
| **LLM** (`assistant/llm.py`) | Intent (provider_lookup / book / view_appointments / unsupported), fuzzy specialty/location, which numbered option was picked. It never writes replies. |
| **Code** (`assistant/engine.py`) | Workflow state machine, identity gate, strict yes/no, slot-pick validation, the `confirmed: true` gate, medical/human/unsupported detection, handoff routing, retry policy. |
| **API** | All facts: patients, providers, slots, booking result. Replies are templated (`render.py`) from API payloads, so a slot/provider/confirmation cannot be invented by the model. |

Key decisions:
- **Safety signals are code, not model.** Medical-advice and "human" detection are regexes that run on every turn before anything else (even mid-confirmation). The LLM can't suppress them.
- **Identifiers never reach the LLM.** Phone, DOB and zip are extracted by regex and masked (`[PHONE]`, `[DOB]`, `[ZIP]`) before the model sees the text. Raw phone/DOB are dropped from session memory right after the search.
- **Confirmation is strict and fail-closed.** Booking happens only from the `AWAITING_CONFIRM` state, on a short unambiguous "yes" (not from the model's opinion). Anything else (including "maybe", a question, or a new pick) re-asks; nothing is booked.
- **Slot picks are validated** against the list that was actually shown. Booking POSTs are never auto-retried (could double-book); idempotent GETs get one retry on 503.
- **Handoffs** (`POST /handoffs`) with the right reason: `medical_advice`, `user_requested`, `unsupported_request`, `identity_unclear` (no match after 2 tries / unresolved multi-match), `no_availability` (2 empty searches, or conflict with nothing left), `api_failure`, `other`. If the handoff call itself fails, the user is told honestly and pointed to the clinic.
- **Conflict handling:** a 409 slot is remembered as rejected (the mock keeps listing `slot_conflict_001` as available), availability is re-fetched, and remaining options are offered.
- **Traces** (`traces/*.jsonl`): per-turn parse source/intent/state, every API call with status, outcome and latency, escalation reasons. All strings pass through a redactor; phone/DOB params are logged as `[REDACTED]`; the API key is never logged. (`grep -rE "555-0|1985|sk-" traces/` is empty after running the evals.)

## Assumptions & limitations
- Phone numbers are normalized to the mock's `XXX-XXXX` form by keeping the last 7 digits (country/area code ignored).
- Identity = phone + DOB (+ zip only to break ties). Real systems would add stronger verification (OTP) and never reveal whether a record exists.
- The medical-advice regex is deliberately broad (favors false escalation over missed advice) and English-only; it would be paired with an LLM classifier + review in production.
- Appointment types, modalities and date-range requests are not supported; availability is fetched without dates.
- Session state is in memory, single user. I did not exercise the live-LLM path against OpenAI in this environment (no key available); the offline parser path is what the evals run. The LLM output is schema-validated and any failure falls back to the keyword parser.
- Booking details shown use provider names looked up from `GET /providers`; if that fails we show provider IDs rather than guess.

## What I'd do next
- Run the eval suite with `--live-llm` in CI and add adversarial cases (prompt injection, "book it" typed before slots are shown, mid-flow topic switches, multi-slot confirmations).
- Reschedule/cancel: reuse the identity gate, list the patient's appointments (`GET /patients/{id}/appointments`), have the user pick one, then a second explicit confirmation before `PATCH/DELETE`; same strict-confirm state, new `AWAITING_CANCEL_CONFIRM` state; rebook reuses the availability flow.
- Production: cache provider lookups, use a small/cheap model for parsing (1 short call per turn; the code path does everything else), per-step latency/cost dashboards, handoff-rate and 409-rate alerts, feature-flag rollout by traffic share with the keyword parser as a rollback/degraded mode, structured trace export (OpenTelemetry) instead of local JSONL.
