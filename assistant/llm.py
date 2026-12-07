"""Turn parsing: deterministic extraction + LLM intent classification.

Division of labour:
  * Code (regex) extracts identifiers (phone, DOB, zip), strict yes/no, and the
    medical-advice / human-request safety flags. These are safety critical, so
    they never depend on the model alone.
  * The LLM (optional) classifies intent and fuzzy fields (specialty, location,
    slot choice). Identifiers are masked before text is sent to the model.
  * If no API key / the call fails, a keyword heuristic stands in (also used by
    the offline eval harness for determinism).
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional

from .trace import PHONE_RE, DOB_RES, ZIP_RE, redact

SPECIALTIES = ("primary_care", "dermatology")
LOCATIONS = ("downtown", "uptown", "lakeside")
INTENTS = ("provider_lookup", "book", "view_appointments", "provide_info", "unsupported", "greeting")

MEDICAL_RE = re.compile(
    r"chest pain|shortness of breath|can'?t breathe|bleeding|overdose|suicid|stroke|heart attack|"
    r"should i (?:wait|worry|take|go to|see)|is it (?:serious|safe|normal)|what medication|"
    r"what should i take|diagnos|symptom|\bpain\b|\bfever\b|rash (?:is|getting)|dosage|am i (?:having|dying)",
    re.I,
)
HUMAN_RE = re.compile(r"\b(human|real person|agent|representative|operator|speak to (?:someone|a person))\b", re.I)
YES_RE = re.compile(
    r"^\s*(y|yes|yep|yeah|yup|sure|ok|okay|confirm|confirmed|correct|go ahead|book it|please do|"
    r"that works|sounds good)\b[\s,.!a-z]*$", re.I)
NO_RE = re.compile(r"^\s*(n|no|nope|nah|don'?t|do not|not|stop|wait|cancel|never ?mind)\b", re.I)


@dataclass
class ParsedTurn:
    intent: str = "provide_info"
    specialty: Optional[str] = None   # enum value, "other" (unsupported), or None
    location: Optional[str] = None    # enum value, "any", "other" (unsupported), or None
    slot_choice: Optional[int] = None  # 1-based index into the slots shown
    decision: Optional[str] = None    # "yes" | "no" | None (code-validated)
    medical_advice: bool = False
    wants_human: bool = False
    phone: Optional[str] = None
    dob: Optional[str] = None
    zip: Optional[str] = None


# ---------------------------------------------------------------- code-side
def extract_identifiers(text):
    """Return (phone, dob, zip, masked_text)."""
    dob = None
    masked = text
    for rx in DOB_RES:
        m = rx.search(masked)
        if m:
            dob = _normalize_dob(m.group(0))
            masked = masked[:m.start()] + " [DOB] " + masked[m.end():]
            break
    phone = None
    m = PHONE_RE.search(masked)
    if m:
        digits = re.sub(r"\D", "", m.group(0))
        phone = "{}-{}".format(digits[-7:-4], digits[-4:])  # mock stores "555-0101"
        masked = masked[:m.start()] + " [PHONE] " + masked[m.end():]
    zipc = None
    m = ZIP_RE.search(masked)
    if m:
        zipc = m.group(0)
        masked = masked[:m.start()] + " [ZIP] " + masked[m.end():]
    return phone, dob, zipc, masked


def _normalize_dob(raw):
    raw = raw.strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%b %d %Y", "%b. %d, %Y"):
        try:
            return datetime.strptime(re.sub(r"(\d)(st|nd|rd|th)", r"\1", raw), fmt).date().isoformat()
        except ValueError:
            continue
    return None


def strict_decision(text):
    t = text.strip()
    if "?" in t:
        return None
    if NO_RE.match(t):
        return "no"
    if YES_RE.match(t) and len(t.split()) <= 6:
        return "yes"
    return None


def _bare_number(masked):
    m = re.match(r"^\D*(?:option|number|slot|choice|#)?\s*#?(\d{1,2})\D*$", masked.strip(), re.I)
    return int(m.group(1)) if m else None


def heuristic_parse(masked):
    """Keyword fallback for intent + fuzzy fields."""
    t = masked.lower()
    p = {}
    if re.search(r"primary care|primary-care|\bpcp\b|family doctor|general", t):
        p["specialty"] = "primary_care"
    elif re.search(r"dermatolog|skin", t):
        p["specialty"] = "dermatology"
    elif re.search(r"cardiolog|pediatric|orthop|neurolog|psychiatr|dentist|oncolog|ophthalm", t):
        p["specialty"] = "other"
    for loc in LOCATIONS:
        if loc in t:
            p["location"] = loc
    if "location" not in p and re.search(r"\bany(where| location)?\b|doesn'?t matter|no preference", t):
        p["location"] = "any"
    if re.search(r"(my|upcoming|existing).{0,20}appointment|look up|when is my|check my", t):
        p["intent"] = "view_appointments"
    elif re.search(r"cancel|reschedul|refill|billing|insurance|prescription", t):
        p["intent"] = "unsupported"
    elif re.search(r"book|schedule|make an appointment|need an appointment|want an appointment|see a doctor", t):
        p["intent"] = "book"
    elif re.search(r"provider|doctors?\b|physician|who (is|are)|which", t):
        p["intent"] = "provider_lookup"
    elif re.search(r"^\s*(hi|hello|hey)\b", t):
        p["intent"] = "greeting"
    else:
        p["intent"] = "provide_info"
    if re.search(r"earliest|soonest|first one|first available", t):
        p["slot_choice"] = 1
    return p


SYSTEM_PROMPT = """You are the language-understanding step of a medical appointment scheduling assistant.
You do NOT answer the user. Output ONE JSON object with these keys only:
- intent: one of provider_lookup | book | view_appointments | provide_info | unsupported | greeting
    provider_lookup = asks which providers/doctors exist (no patient info needed)
    book = wants to schedule an appointment
    view_appointments = wants to see their existing appointments
    provide_info = just answering a question we asked (specialty, location, a choice, identifiers)
    unsupported = anything else (cancel, reschedule, billing, prescriptions, insurance...)
- specialty: primary_care | dermatology | other (a specialty we don't offer) | null
- location: downtown | uptown | lakeside | any (user has no preference) | other (a place we don't offer) | null
- slot_choice: integer 1-based index of the option the user picked from a numbered list, else null
Phone numbers, birth dates and zip codes are masked as [PHONE], [DOB], [ZIP]; ignore them.
Context (current workflow state and what was last asked) is given for disambiguation only."""


def llm_parse(masked, context, api_key, model, base_url, timeout=30):
    body = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Context: {}\nUser message: {}".format(json.dumps(context), masked)},
        ],
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + (api_key or "none"),
                 "User-Agent": "scheduling-assistant/0.1"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read())
    return json.loads(out["choices"][0]["message"]["content"])


class TurnParser:
    def __init__(self, use_llm=True, tracer=None):
        # Any OpenAI-compatible endpoint works (OpenAI, Ollama, Groq, Gemini...).
        self.base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
        self.api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.model = os.environ.get("LLM_MODEL") or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        local = "localhost" in self.base_url or "127.0.0.1" in self.base_url  # e.g. Ollama needs no key
        self.use_llm = use_llm and (bool(self.api_key) or local)
        self.tracer = tracer

    def parse(self, text, context):
        phone, dob, zipc, masked = extract_identifiers(text)
        started = time.time()
        source, raw = "heuristic", heuristic_parse(masked)
        if self.use_llm:
            try:
                raw = llm_parse(masked, context, self.api_key, self.model, self.base_url)
                source = "llm"
            except Exception as err:  # degrade gracefully; never crash the conversation
                detail = type(err).__name__
                if isinstance(err, urllib.error.HTTPError):
                    body = err.read().decode("utf-8", "ignore")[:200]
                    detail += " {} {}".format(err.code, redact(body))
                source = "heuristic(llm_error:{})".format(detail)
        p = ParsedTurn(phone=phone, dob=dob, zip=zipc)
        intent = raw.get("intent")
        p.intent = intent if intent in INTENTS else "provide_info"
        spec = raw.get("specialty")
        p.specialty = spec if spec in SPECIALTIES + ("other",) else None
        loc = raw.get("location")
        p.location = loc if loc in LOCATIONS + ("any", "other") else None
        choice = raw.get("slot_choice")
        p.slot_choice = choice if isinstance(choice, int) and not isinstance(choice, bool) else None
        # Deterministic overrides / safety flags
        bare = _bare_number(masked)
        if bare is not None:
            p.slot_choice = bare
        p.decision = strict_decision(text)
        p.medical_advice = bool(MEDICAL_RE.search(text))
        p.wants_human = bool(HUMAN_RE.search(text))
        if self.tracer:
            d = asdict(p)
            for k in ("phone", "dob", "zip"):
                d[k] = bool(d[k])  # log presence only
            self.tracer.parsed(source, d, context.get("state"), (time.time() - started) * 1000)
        return p
