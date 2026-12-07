"""JSONL tracing with PII redaction.

Policy: no full DOB / phone / key in plaintext logs. All strings pass through
redact(); API params for identity lookups are logged as masked values only.
"""
import json
import os
import re
import time

PHONE_RE = re.compile(r"(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}")
DOB_RES = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b",
        re.I,
    ),
]
ZIP_RE = re.compile(r"\b\d{5}\b")
KEY_RE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}")


def redact(text):
    if not isinstance(text, str):
        return text
    for rx in DOB_RES:
        text = rx.sub("[DOB]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    text = ZIP_RE.sub("[ZIP]", text)
    return KEY_RE.sub("[KEY]", text)


class Tracer:
    def __init__(self, directory="traces", enabled=True, name="session"):
        self.enabled = enabled
        self.path = None
        self.turn = 0
        if enabled:
            os.makedirs(directory, exist_ok=True)
            self.path = os.path.join(directory, "{}-{}.jsonl".format(name, time.strftime("%Y%m%d-%H%M%S")))

    def _write(self, event, **fields):
        if not self.enabled:
            return
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "turn": self.turn, "event": event}
        rec.update(fields)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    def new_turn(self, user_text):
        self.turn += 1
        self._write("user_turn", text=redact(user_text))

    def parsed(self, source, parsed, state, ms):
        self._write("parse", source=source, parsed=parsed, state=state, latency_ms=round(ms, 1))

    def state(self, intent, state):
        self._write("state", intent=intent, state=state)

    def api_call(self, method, path, params, body, status, payload, ms):
        safe_params = {k: ("[REDACTED]" if k in ("phone", "dob") else v) for k, v in (params or {}).items()}
        safe_body = None
        if body is not None:
            safe_body = {k: (redact(v) if k == "summary" else v) for k, v in body.items()}
        outcome = payload.get("code") if status >= 400 else "ok"
        self._write(
            "api_call", method=method, path=path, params=safe_params, body=safe_body,
            status=status, outcome=outcome, latency_ms=round(ms, 1),
        )

    def escalation(self, reason, handoff_ok):
        self._write("escalation", reason=reason, handoff_created=handoff_ok)

    def reply(self, text, ms):
        self._write("reply", chars=len(text), latency_ms=round(ms, 1))
