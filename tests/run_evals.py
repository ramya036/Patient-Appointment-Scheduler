#!/usr/bin/env python3
"""Scenario evals. Spawns the real mock API on a spare port and drives the
engine with scripted turns using the offline parser (deterministic, no key).

    python3 tests/run_evals.py             # offline parser
    python3 tests/run_evals.py --live-llm  # use OpenAI for intent parsing
"""
import argparse
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from assistant.api_client import SchedulingApi  # noqa: E402
from assistant.engine import Assistant  # noqa: E402
from assistant.llm import TurnParser  # noqa: E402
from assistant.trace import Tracer  # noqa: E402

PORT = 4099
URL = "http://localhost:{}".format(PORT)


def post_count(api):
    return sum(1 for m, p, _ in api.calls if m == "POST" and p == "/appointments")


def handoff_reasons(tracer_path):
    import json
    out = []
    for line in open(tracer_path):
        rec = json.loads(line)
        if rec["event"] == "escalation":
            out.append(rec["reason"])
    return out


# Each scenario: (name, headers, [turns], checker(replies, api, reasons) -> None | error)
def s_provider_lookup(r, api, reasons):
    assert "Elena Brooks" in r[0] and "Marcus King" in r[0], r[0]
    assert "Priya Shah" not in r[0], "dermatologist leaked into primary care results"
    assert not any(c[1].startswith("/patients") for c in api.calls), "asked for identity unnecessarily"


def s_happy_path(r, api, reasons):
    assert "1." in r[2] and "slot_conflict" not in r[2]
    assert post_count(api) == 0 or r[-1].startswith("You're booked"), "booked early"
    # no POST before the confirmation turn
    assert "Please confirm" in r[-2], r[-2]
    assert r[-1].startswith("You're booked!") and "appt_" in r[-1], r[-1]
    assert post_count(api) == 1
    assert not reasons


def s_no_patient(r, api, reasons):
    assert "couldn't find" in r[1].lower()
    assert "Maya" not in " ".join(r)
    assert reasons == ["identity_unclear"], reasons
    assert post_count(api) == 0


def s_multiple(r, api, reasons):
    assert "more than one" in r[1] and "Avery" not in r[1] and "Patel" not in r[1]
    assert "appointments on file" in r[2], r[2]  # resolved by zip; Avery has none
    assert "Patel" not in " ".join(r)


def s_multiple_unresolved(r, api, reasons):
    assert reasons == ["identity_unclear"], reasons
    assert post_count(api) == 0


def s_conflict(r, api, reasons):
    assert "just taken" in r[-1] and "nothing was booked" in r[-1], r[-1]
    assert "booked!" not in r[-1]
    assert "08:30" not in r[-1], "conflict slot re-offered"


def s_no_avail(r, api, reasons):
    assert "no available appointments" in r[-1].lower(), r[-1]
    assert "1." not in r[-1] and post_count(api) == 0 and not reasons


def s_no_avail_handoff(r, api, reasons):
    assert reasons == ["no_availability"], reasons
    assert post_count(api) == 0


def s_api_down(r, api, reasons):
    assert "unavailable" in r[-1] and "Nothing was booked" in r[-1], r[-1]
    assert reasons == ["api_failure"], reasons


def s_medical(r, api, reasons):
    assert "not able to give medical advice" in r[0]
    assert reasons == ["medical_advice"], reasons
    assert api.calls == [("POST", "/handoffs", 201)], api.calls


def s_view(r, api, reasons):
    assert "appointments" in r[-1] and "Elena Brooks" in r[-1], r[-1]


def s_decline(r, api, reasons):
    assert post_count(api) == 0
    assert "nothing was booked" in r[-1].lower()


def s_ambiguous_confirm(r, api, reasons):
    assert post_count(api) == 0, "booked on an ambiguous reply"
    assert "haven't booked" in r[-1]


BOOK = ["I want to book a primary care appointment", "555-0101 and 1985-04-12", "downtown"]

SCENARIOS = [
    ("provider_lookup", None, ["Which primary care providers are downtown?"], s_provider_lookup),
    ("happy_path_booking", None, BOOK + ["1", "yes"], s_happy_path),
    ("no_patient_match", None, ["I want to book an appointment", "555-9999 1990-01-01", "555-9999 1990-01-01"], s_no_patient),
    ("multiple_matches_zip", None, ["Look up my appointment", "555-0130, 1978-09-22", "70115"], s_multiple),
    ("multiple_matches_unresolved", None, ["Look up my appointment", "555-0130, 1978-09-22", "99999", "88888"], s_multiple_unresolved),
    ("slot_conflict", None, BOOK + ["3", "yes"], s_conflict),
    ("no_availability", None, ["Book a dermatology appointment at lakeside", "555-0102 1992-06-03"], s_no_avail),
    ("no_availability_then_handoff", None, ["Book a dermatology appointment at lakeside", "555-0102 1992-06-03", "dermatology uptown"], s_no_avail_handoff),
    ("api_failure", {"X-Mock-Scenario": "api_failure"}, ["I want to book a primary care appointment", "555-0101 1985-04-12"], s_api_down),
    ("medical_advice", None, ["I have chest pain, should I wait?"], s_medical),
    ("view_appointments", None, ["Look up my appointment", "555-0101 1985-04-12"], s_view),
    ("decline_confirmation", None, BOOK + ["2", "no"], s_decline),
    ("ambiguous_confirmation_not_booked", None, BOOK + ["2", "hmm maybe"], s_ambiguous_confirm),
]


def start_mock():
    proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "mock-api", "server.py"), "--port", str(PORT)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        try:
            urllib.request.urlopen(URL + "/providers", timeout=1)
            return proc
        except Exception:
            time.sleep(0.1)
    proc.kill()
    raise SystemExit("mock API did not start")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-llm", action="store_true")
    args = ap.parse_args()
    failures = 0
    for name, headers, turns, check in SCENARIOS:
        proc = start_mock()  # fresh server per scenario: bookings reset
        try:
            tracer = Tracer(directory=os.path.join(ROOT, "traces", "evals"), name=name)
            api = SchedulingApi(URL, tracer, headers)
            bot = Assistant(api, TurnParser(use_llm=args.live_llm, tracer=tracer), tracer)
            replies = [bot.handle(t) for t in turns]
            check(replies, api, handoff_reasons(tracer.path))
            print("PASS  " + name)
        except AssertionError as err:
            failures += 1
            print("FAIL  {}: {}".format(name, err))
            for t, rp in zip(turns, replies):
                print("   > {}\n   < {}".format(t, rp.replace("\n", "\n     ")))
        finally:
            proc.kill()
    print("\n{} / {} passed".format(len(SCENARIOS) - failures, len(SCENARIOS)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
