"""Templated rendering. Every fact shown to the user comes from an API payload
passed in here; the LLM never writes slot/provider/appointment text."""
from datetime import datetime

LABELS = {"primary_care": "primary care", "dermatology": "dermatology"}


def label(value):
    return LABELS.get(value, value or "")


def fmt_time(iso):
    dt = datetime.fromisoformat(iso)
    return "{} {} {}, {}".format(dt.strftime("%a"), dt.strftime("%b"), dt.day, dt.strftime("%I:%M %p").lstrip("0"))


def providers(items):
    lines = []
    for p in items:
        modes = ", ".join(m.replace("_", " ") for m in p.get("modalities", []))
        lines.append("  - {} ({}) at {}; {}".format(
            p["name"], label(p["specialty"]), ", ".join(p["locations"]), modes))
    return "\n".join(lines)


def slots(items, names):
    lines = []
    for i, s in enumerate(items, 1):
        lines.append("  {}. {} with {} at {} ({})".format(
            i, fmt_time(s["startTime"]), names.get(s["providerId"], s["providerId"]),
            s["location"], label(s["specialty"])))
    return "\n".join(lines)


def slot_one(s, names):
    return "{} with {} at {} ({})".format(
        fmt_time(s["startTime"]), names.get(s["providerId"], s["providerId"]), s["location"], label(s["specialty"]))


def appointments(items, names):
    return "\n".join(
        "  - {} with {} at {} ({}), status: {}".format(
            fmt_time(a["startTime"]), names.get(a["providerId"], a["providerId"]),
            a["location"], label(a["specialty"]), a["status"])
        for a in items)
