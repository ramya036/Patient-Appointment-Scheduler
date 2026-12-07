"""Deterministic workflow engine.

The LLM only parses turns (see llm.py). Everything that matters for safety is
decided here, in code:

  * identity gate before booking / appointment details
  * slots shown are ONLY those returned by the API; picks are validated against
    the list we showed
  * `confirmed: true` is sent only from the AWAITING_CONFIRM state, after a
    strict yes on the exact slot that was displayed
  * handoff triggers (medical advice, human request, unsupported, API down,
    unclear identity, no availability)
"""
import time
from dataclasses import dataclass, field
from typing import Optional

from . import render
from .api_client import ApiError, SchedulingApi, SlotTaken, Unavailable
from .llm import TurnParser
from .trace import Tracer, redact

HELP = ("I can help you find a provider, book an appointment, or look up your existing "
        "appointments. What would you like to do?")


@dataclass
class Session:
    intent: Optional[str] = None
    specialty: Optional[str] = None
    location: Optional[str] = None
    location_any: bool = False
    phone: Optional[str] = None
    dob: Optional[str] = None
    zip: Optional[str] = None
    patient: Optional[dict] = None
    candidates: list = field(default_factory=list)
    id_attempts: int = 0
    zip_attempts: int = 0
    slots: list = field(default_factory=list)
    pending_slot: Optional[dict] = None
    rejected_slots: set = field(default_factory=set)
    empty_results: int = 0
    names: dict = field(default_factory=dict)


class Assistant:
    def __init__(self, api: SchedulingApi, parser: TurnParser, tracer: Tracer):
        self.api, self.parser, self.tracer = api, parser, tracer
        self.s = Session()

    # ------------------------------------------------------------ public
    def handle(self, text):
        started = time.time()
        self.tracer.new_turn(text)
        s = self.s
        context = {
            "state": self.state_name(),
            "last_asked": self.state_name(),
            "slots_shown": len(s.slots),
            "current_intent": s.intent,
        }
        parsed = self.parser.parse(text, context)
        try:
            reply = self._dispatch(parsed, text)
        except Unavailable:
            reply = self._api_down(text)
        except ApiError as err:
            reply = self._handoff("other", "Unexpected API error ({}).".format(err.code), text,
                                  "Something went wrong on the scheduling side.")
        self.tracer.state(self.s.intent, self.state_name())
        self.tracer.reply(reply, (time.time() - started) * 1000)
        return reply

    def state_name(self):
        s = self.s
        if s.pending_slot:
            return "AWAITING_CONFIRM"
        if s.slots:
            return "SHOWING_SLOTS"
        if s.candidates:
            return "NEED_ZIP"
        if s.intent in ("book", "view_appointments") and not s.patient:
            return "NEED_IDENTITY"
        if s.intent == "book":
            return "NEED_SEARCH_PARAMS"
        return "IDLE"

    # ---------------------------------------------------------- dispatch
    def _dispatch(self, p, text):
        s = self.s
        # 1. Safety first: medical advice and human requests beat everything.
        if p.medical_advice:
            return self._handoff(
                "medical_advice", "User asked a medical question; assistant gave no advice.", text,
                "I'm not able to give medical advice. If this could be an emergency, please call 911 "
                "(or your local emergency number) right away.")
        if p.wants_human:
            return self._handoff("user_requested", "User asked for a human.", text, "Of course.")

        # 2. Confirmation gate.
        if s.pending_slot:
            return self._confirmation_turn(p)

        # 3. Merge what the user told us.
        if p.intent == "unsupported":
            return self._handoff(
                "unsupported_request", "Request outside supported scope (cancel/reschedule/other).", text,
                "I can only find providers, book new appointments, and look up appointments. "
                "Changes like cancelling or rescheduling need a team member.")
        if p.specialty == "other" or p.location == "other":
            return self._handoff(
                "unsupported_request", "Unsupported specialty or location requested.", text,
                "We currently only support primary care and dermatology at downtown, uptown and "
                "lakeside locations, so I can't help with that request here.")
        if p.intent in ("provider_lookup", "book", "view_appointments"):
            if s.intent != p.intent:
                s.slots, s.pending_slot = [], None
            s.intent = p.intent
        if p.specialty and p.specialty != s.specialty:
            s.specialty, s.slots = p.specialty, []
        if p.location == "any":
            s.location_any = True
            if s.location:
                s.location, s.slots = None, []
        elif p.location and p.location != s.location:
            s.location, s.location_any, s.slots = p.location, False, []
        if p.phone:
            s.phone = p.phone
        if p.dob:
            s.dob = p.dob
        if p.zip:
            s.zip = p.zip

        # 4. Route.
        if s.intent == "provider_lookup":
            return self._provider_lookup()
        if s.intent == "book":
            return self._book_flow(p)
        if s.intent == "view_appointments":
            return self._view_flow()
        return HELP

    # ------------------------------------------------------- provider lookup
    def _provider_lookup(self):
        s = self.s
        items = self.api.get_providers(s.specialty, s.location)
        s.intent = None
        scope = " ".join(x for x in (render.label(s.specialty), "providers") if x)
        where = " at {}".format(s.location) if s.location else ""
        if not items:
            return ("I couldn't find any {}{}. You can try a different specialty or location "
                    "(primary care or dermatology; downtown, uptown or lakeside).".format(scope, where))
        return "Here are the {}{}:\n{}\nWould you like to book an appointment?".format(
            scope, where, render.providers(items))

    # -------------------------------------------------------------- identity
    def _ensure_identity(self):
        """Return a reply string if identity is not yet established, else None."""
        s = self.s
        if s.patient:
            return None
        if s.candidates:
            return self._resolve_by_zip()
        if not s.phone and not s.dob:
            return "First I need to verify who you are. What's your phone number and date of birth?"
        if not s.phone:
            return "Thanks. What's the phone number on your record?"
        if not s.dob:
            return "Thanks. And what's your date of birth (e.g. 1985-04-12)?"
        matches = self.api.search_patients(s.phone, s.dob)
        s.phone = s.dob = None  # don't keep identifiers around longer than needed
        if len(matches) == 1:
            s.patient = matches[0]
            return None
        if len(matches) == 0:
            s.id_attempts += 1
            if s.id_attempts >= 2:
                return self._handoff(
                    "identity_unclear", "No patient match after two attempts.", "",
                    "I still couldn't find a matching record, so I can't proceed safely.")
            return ("I couldn't find a patient record matching those details. Please double-check "
                    "your phone number and date of birth and try again, or say 'human' to reach our team.")
        s.candidates = matches
        return ("I found more than one record with those details. To tell them apart, what's the "
                "zip code on your record?")

    def _resolve_by_zip(self):
        s = self.s
        if not s.zip:
            return "What's the zip code on your record?"
        match = [c for c in s.candidates if c["zipCode"] == s.zip]
        s.zip = None
        if len(match) == 1:
            s.patient, s.candidates = match[0], []
            return None
        s.zip_attempts += 1
        if s.zip_attempts >= 2 or len(match) > 1:
            return self._handoff(
                "identity_unclear", "Multiple patient records matched and could not be disambiguated.", "",
                "I couldn't confidently tell which record is yours, so I'm not going to proceed.")
        return "That zip code doesn't match our records. Could you try once more?"

    def _verified_prefix(self):
        return "Thanks {}, you're verified. ".format(self.s.patient["firstName"])

    # ----------------------------------------------------------------- book
    def _book_flow(self, p):
        s = self.s
        had_identity = bool(s.patient)
        reply = self._ensure_identity()
        if reply:
            return reply
        prefix = "" if had_identity else self._verified_prefix()
        if not s.specialty:
            return prefix + "Which specialty do you need: primary care or dermatology?"
        if not (s.location or s.location_any):
            return prefix + "Which location would you like (downtown, uptown, lakeside), or any?"

        if s.slots:  # a list was shown on an earlier turn: interpret the pick
            return self._pick_slot(p.slot_choice)

        slots = self.api.get_availability(s.patient["patientId"], s.specialty, s.location)
        slots = [x for x in slots if x["slotId"] not in s.rejected_slots and x.get("available", True)]
        if not slots:
            return prefix + self._no_availability()
        s.empty_results = 0
        s.slots = slots
        s.names = self._provider_names()
        return prefix + "Here are the available times:\n{}\nReply with the number you'd like.".format(
            render.slots(slots, s.names))

    def _no_availability(self):
        s = self.s
        s.empty_results += 1
        what = "{}{}".format(render.label(s.specialty), " at " + s.location if s.location else "")
        if s.empty_results >= 2:
            return self._handoff(
                "no_availability", "No availability found after trying alternatives.", "",
                "I still don't see any openings for {}.".format(what))
        s.specialty = s.location = None
        s.location_any = False
        return ("There are no available appointments for {}. I won't guess at times. Would you like "
                "to try a different specialty or location? Or say 'human' to reach our team.".format(what))

    def _pick_slot(self, choice):
        s = self.s
        if not choice or not 1 <= choice <= len(s.slots):
            return "Please reply with a number between 1 and {} from the list:\n{}".format(
                len(s.slots), render.slots(s.slots, s.names))
        s.pending_slot = s.slots[choice - 1]
        return self._confirm_prompt()

    def _confirm_prompt(self):
        s = self.s
        return "Please confirm: book {} for you? Reply 'yes' to book, or 'no' to choose a different time.".format(
            render.slot_one(s.pending_slot, s.names))

    def _confirmation_turn(self, p):
        s = self.s
        if p.slot_choice and 1 <= p.slot_choice <= len(s.slots) and p.decision is None:
            s.pending_slot = s.slots[p.slot_choice - 1]
            return self._confirm_prompt()
        if p.decision == "no":
            s.pending_slot = None
            return "No problem, nothing was booked. Here are the options again:\n{}\nReply with a number.".format(
                render.slots(s.slots, s.names))
        if p.decision == "yes":
            return self._do_booking()
        return "I haven't booked anything yet. " + self._confirm_prompt()

    def _do_booking(self):
        s = self.s
        slot = s.pending_slot
        try:
            appt = self.api.book(s.patient["patientId"], slot["slotId"])
        except SlotTaken:
            s.rejected_slots.add(slot["slotId"])
            s.pending_slot = None
            fresh = self.api.get_availability(s.patient["patientId"], s.specialty, s.location)
            s.slots = [x for x in fresh if x["slotId"] not in s.rejected_slots]
            if not s.slots:
                return self._handoff(
                    "no_availability", "Selected slot was taken and no alternatives remain.", "",
                    "That time was just taken by someone else, and nothing was booked.")
            return ("Sorry, that time was just taken by another booking, so nothing was booked. "
                    "Here are the remaining options:\n{}\nReply with a number.".format(
                        render.slots(s.slots, s.names)))
        reply = "You're booked! Appointment {}: {}.".format(
            appt["appointmentId"], render.slot_one(appt, s.names))
        s.pending_slot, s.slots, s.intent = None, [], None
        s.specialty = s.location = None
        s.location_any = False
        return reply

    # ----------------------------------------------------------------- view
    def _view_flow(self):
        s = self.s
        reply = self._ensure_identity()
        if reply:
            return reply
        appts = self.api.get_appointments(s.patient["patientId"])
        names = self._provider_names()
        s.intent = None
        if not appts:
            return "You don't have any appointments on file."
        return "Here are your appointments:\n{}".format(render.appointments(appts, names))

    # -------------------------------------------------------------- helpers
    def _provider_names(self):
        try:
            return {p["providerId"]: p["name"] for p in self.api.get_providers()}
        except ApiError:
            return {}

    def _reset(self):
        self.s = Session(rejected_slots=self.s.rejected_slots)

    def _api_down(self, text):
        return self._handoff(
            "api_failure", "Scheduling API unavailable during request.", text,
            "The scheduling system is currently unavailable, so I can't complete this right now. "
            "Nothing was booked or changed.")

    def _handoff(self, reason, summary, user_text, message):
        pid = self.s.patient["patientId"] if self.s.patient else None
        if user_text:
            summary += " User said (redacted): " + redact(user_text)[:200]
        try:
            h = self.api.create_handoff(reason, summary, pid)
            ok = True
            tail = " I've passed this to a member of our team (reference {}); they'll follow up with you.".format(
                h.get("handoffId"))
        except ApiError:
            ok = False
            tail = (" I also couldn't reach our team's queue just now, so please call the clinic "
                    "directly or try again shortly.")
        self.tracer.escalation(reason, ok)
        self._reset()
        return message + tail
