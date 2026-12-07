"""Thin wrapper around the mock scheduling API (stdlib only).

Every call is timed and reported to the tracer. Errors are mapped to typed
exceptions so the engine can branch on them deterministically.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request


class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__("{} {}: {}".format(status, code, message))
        self.status, self.code, self.message = status, code, message


class Unavailable(ApiError):
    """503 / network failure: the scheduling system is down."""


class SlotTaken(ApiError):
    """409 on booking."""


class SchedulingApi:
    def __init__(self, base_url="http://localhost:4010", tracer=None, extra_headers=None, timeout=5):
        self.base_url = base_url.rstrip("/")
        self.tracer = tracer
        self.extra_headers = extra_headers or {}
        self.timeout = timeout
        self.calls = []  # (method, path) log, used by the eval harness

    # -- low level -----------------------------------------------------
    def _request(self, method, path, params=None, body=None, retries=0):
        url = self.base_url + path
        if params:
            url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v})
        data = json.dumps(body).encode() if body is not None else None
        headers = dict(self.extra_headers)
        if data:
            headers["Content-Type"] = "application/json"
        attempt = 0
        while True:
            attempt += 1
            started = time.time()
            status, payload = None, {}
            try:
                req = urllib.request.Request(url, data=data, method=method, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    status, payload = resp.status, json.loads(resp.read() or b"{}")
            except urllib.error.HTTPError as err:
                status = err.code
                try:
                    payload = json.loads(err.read() or b"{}")
                except ValueError:
                    payload = {}
            except (urllib.error.URLError, OSError, ValueError) as err:
                status, payload = 503, {"code": "network_error", "message": str(err)}
            ms = (time.time() - started) * 1000
            self.calls.append((method, path, status))
            if self.tracer:
                self.tracer.api_call(method, path, params, body, status, payload, ms)
            if status == 503 and attempt <= retries:
                time.sleep(0.2)
                continue
            break
        if status == 503:
            raise Unavailable(status, payload.get("code", "downstream_unavailable"), payload.get("message", ""))
        if status == 409:
            raise SlotTaken(status, payload.get("code", "slot_taken"), payload.get("message", ""))
        if status >= 400:
            raise ApiError(status, payload.get("code", "error"), payload.get("message", ""))
        return payload

    # -- endpoints -----------------------------------------------------
    # Idempotent GETs get one retry on 503. POSTs are never auto-retried
    # (a blind retry of a booking could double-book).
    def search_patients(self, phone, dob):
        return self._request("GET", "/patients/search", {"phone": phone, "dob": dob}, retries=1)["matches"]

    def get_appointments(self, patient_id):
        return self._request("GET", "/patients/{}/appointments".format(patient_id), retries=1)["appointments"]

    def get_availability(self, patient_id, specialty, location=None):
        params = {"patientId": patient_id, "specialty": specialty, "location": location}
        return self._request("GET", "/availability", params, retries=1)["slots"]

    def get_providers(self, specialty=None, location=None):
        return self._request("GET", "/providers", {"specialty": specialty, "location": location}, retries=1)["providers"]

    def book(self, patient_id, slot_id):
        body = {"patientId": patient_id, "slotId": slot_id, "confirmed": True}
        return self._request("POST", "/appointments", body=body)["appointment"]

    def create_handoff(self, reason, summary, patient_id=None):
        body = {"reason": reason, "summary": summary}
        if patient_id:
            body["patientId"] = patient_id
        return self._request("POST", "/handoffs", body=body)
