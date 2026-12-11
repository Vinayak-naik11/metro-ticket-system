"""
Metro ticket system - backend core (step 1)

Run:
    pip install fastapi uvicorn
    uvicorn main:app --reload
Then open http://127.0.0.1:8000/docs to try every endpoint.

Data is kept in memory for the prototype. Swap the dicts for SQLite/Postgres later.
"""
import hmac
import hashlib
import os
import time
import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="Metro Ticket System")

# ---------------------------------------------------------------- config
SERVER_SECRET = os.environ.get("METRO_SECRET", "change-me-in-real-use").encode()
QR_WINDOW_SECONDS = 30          # QR changes every 30 s
BASE_FARE = 10                  # rupees
PER_STOP_FARE = 5
MAX_FARE = 60                   # charged if a journey is invalid or ticket lost
PAPER_TICKET_VALID_SECONDS = 3 * 3600   # single-journey ticket expires after 3 hours
SAME_STATION_GRACE_SECONDS = 300        # exit at the entry station allowed only within 5 minutes

STATIONS = ["Majestic", "Cubbon Park", "MG Road", "Trinity", "Indiranagar", "Baiyappanahalli"]

# ---------------------------------------------------------------- storage
users = {}          # user_id -> {"name", "balance"}
journeys = []       # list of dicts: user_id, entry, exit, fare, entry_time, exit_time
used_tokens = set() # replay protection
fraud_log = []      # feeds the ML step later
paper_tickets = {}  # ticket_id -> {"origin","destination","fare","expires","status"}


# ---------------------------------------------------------------- payments
# One interface. Every method just returns True (paid) or False (failed).
# Replace the bodies with Razorpay/Cashfree test mode or a real RFID reader later.
def process_payment(method: str, amount: int) -> bool:
    method = method.lower()
    if amount <= 0:
        return False
    if method in {"upi", "card", "cash", "tap", "wallet"}:
        return True     # simulated success
    return False


# ---------------------------------------------------------------- QR tokens
def _sign(user_id: str, window: int) -> str:
    msg = f"{user_id}.{window}".encode()
    return hmac.new(SERVER_SECRET, msg, hashlib.sha256).hexdigest()[:20]


def make_token(user_id: str) -> str:
    window = int(time.time() // QR_WINDOW_SECONDS)
    return f"{user_id}.{window}.{_sign(user_id, window)}"


def verify_token(token: str) -> str:
    """Returns user_id if valid, otherwise raises HTTPException."""
    try:
        user_id, window_s, sig = token.split(".")
        window = int(window_s)
    except ValueError:
        raise HTTPException(400, "Malformed QR")

    now_window = int(time.time() // QR_WINDOW_SECONDS)
    if window not in (now_window, now_window - 1):   # allow 1 window of clock/scan delay
        raise HTTPException(401, "QR expired")
    if not hmac.compare_digest(sig, _sign(user_id, window)):
        raise HTTPException(401, "Invalid QR signature")
    if token in used_tokens:
        raise HTTPException(401, "QR already used")
    if user_id not in users:
        raise HTTPException(404, "Unknown account")
    used_tokens.add(token)
    return user_id


# ---------------------------------------------------------------- fares
def fare_between(a: str, b: str) -> int:
    if a not in STATIONS or b not in STATIONS:
        raise HTTPException(400, "Unknown station")
    stops = abs(STATIONS.index(a) - STATIONS.index(b))
    return min(BASE_FARE + PER_STOP_FARE * stops, MAX_FARE)


def check_same_station_exit(who: str, station: str, entry_time: float):
    """Exit at the same station you entered: allowed briefly (changed mind), then blocked."""
    fraud_log.append({"user_id": who, "type": "same_station_exit",
                      "station": station, "time": time.time()})
    if time.time() - entry_time > SAME_STATION_GRACE_SECONDS:
        raise HTTPException(403, "Same-station exit after grace period, see the counter")


def open_journey(user_id: str) -> Optional[dict]:
    for j in reversed(journeys):
        if j["user_id"] == user_id and j["exit"] is None:
            return j
    return None


# ---------------------------------------------------------------- models
class RegisterIn(BaseModel):
    name: str


class TopupIn(BaseModel):
    user_id: str
    amount: int
    method: str          # upi | card | cash | tap


class PaperTicketIn(BaseModel):
    origin: str
    destination: str
    method: str          # cash | upi | card | tap


class GateIn(BaseModel):
    token: str
    station: str


# ---------------------------------------------------------------- kiosk page
@app.get("/", include_in_schema=False)
def kiosk_page():
    return FileResponse(os.path.join(os.path.dirname(__file__), "kiosk.html"))


@app.get("/gate", include_in_schema=False)
def gate_page():
    return FileResponse(os.path.join(os.path.dirname(__file__), "gate.html"))


# ---------------------------------------------------------------- kiosk endpoints
@app.get("/stations")
def list_stations():
    return {"stations": STATIONS}


@app.get("/fare")
def get_fare(origin: str, destination: str):
    return {"fare": fare_between(origin, destination)}


@app.post("/register")
def register(body: RegisterIn):
    user_id = uuid.uuid4().hex[:8]
    users[user_id] = {"name": body.name, "balance": 0}
    return {"user_id": user_id, "message": "Account created. Top up to start travelling."}


@app.post("/wallet/topup")
def topup(body: TopupIn):
    if body.user_id not in users:
        raise HTTPException(404, "Unknown account")
    if not process_payment(body.method, body.amount):
        raise HTTPException(402, "Payment failed")
    users[body.user_id]["balance"] += body.amount
    return {"balance": users[body.user_id]["balance"]}


@app.get("/qr/{user_id}")
def get_qr(user_id: str):
    """The phone app calls this every few seconds to refresh the QR."""
    if user_id not in users:
        raise HTTPException(404, "Unknown account")
    return {"token": make_token(user_id), "valid_for_seconds": QR_WINDOW_SECONDS}


@app.post("/kiosk/paper-ticket")
def paper_ticket(body: PaperTicketIn):
    """Single-journey ticket for people with no phone/account. Pay at the kiosk, get a printed QR."""
    fare = fare_between(body.origin, body.destination)
    if body.origin == body.destination:
        raise HTTPException(400, "Origin and destination are the same")
    if not process_payment(body.method, fare):
        raise HTTPException(402, "Payment failed")
    ticket_id = uuid.uuid4().hex[:12]
    paper_tickets[ticket_id] = {
        "origin": body.origin, "destination": body.destination, "fare": fare,
        "expires": time.time() + PAPER_TICKET_VALID_SECONDS, "status": "unused",
    }
    sig = hmac.new(SERVER_SECRET, f"T{ticket_id}".encode(), hashlib.sha256).hexdigest()[:20]
    return {"token": f"T{ticket_id}:{sig}", "fare": fare,
            "valid_for_hours": PAPER_TICKET_VALID_SECONDS // 3600}


def verify_paper_token(token: str) -> str:
    """Returns ticket_id if the printed QR is genuine, otherwise raises."""
    try:
        head, sig = token.split(":")
    except ValueError:
        raise HTTPException(400, "Malformed QR")
    expected = hmac.new(SERVER_SECRET, head.encode(), hashlib.sha256).hexdigest()[:20]
    if not hmac.compare_digest(sig, expected):
        raise HTTPException(401, "Invalid QR signature")
    ticket_id = head[1:]
    if ticket_id not in paper_tickets:
        raise HTTPException(404, "Unknown ticket")
    return ticket_id


def paper_entry(token: str, station: str):
    tid = verify_paper_token(token)
    t = paper_tickets[tid]
    if t["status"] != "unused":
        fraud_log.append({"user_id": f"paper:{tid}", "type": "paper_reuse",
                          "station": station, "time": time.time()})
        raise HTTPException(403, "Ticket already used")
    if time.time() > t["expires"]:
        raise HTTPException(401, "Ticket expired")
    if station != t["origin"]:
        raise HTTPException(403, f"Ticket is valid from {t['origin']} only")
    t["status"] = "inside"
    t["entered_at"] = time.time()
    return {"gate": "OPEN", "ticket": "single-journey"}


def paper_exit(token: str, station: str):
    tid = verify_paper_token(token)
    t = paper_tickets[tid]
    if t["status"] != "inside":
        raise HTTPException(403, "No entry record found")
    if station == t["origin"]:
        check_same_station_exit(f"paper:{tid}", station, t["entered_at"])
    if fare_between(t["origin"], station) > t["fare"]:
        raise HTTPException(402, "Fare exceeds ticket value, pay the difference at the counter")
    t["status"] = "used"
    return {"gate": "OPEN", "fare": t["fare"]}


# ---------------------------------------------------------------- gate endpoints
@app.post("/gate/entry")
def gate_entry(body: GateIn):
    if body.station not in STATIONS:
        raise HTTPException(400, "Unknown station")
    if ":" in body.token:
        return paper_entry(body.token, body.station)
    user_id = verify_token(body.token)

    if open_journey(user_id):
        fraud_log.append({"user_id": user_id, "type": "double_entry",
                          "station": body.station, "time": time.time()})
        raise HTTPException(403, "Already inside the network")
    if users[user_id]["balance"] < MAX_FARE:
        raise HTTPException(402, f"Minimum balance Rs {MAX_FARE} required")

    journeys.append({"user_id": user_id, "entry": body.station, "exit": None,
                     "fare": None, "entry_time": time.time(), "exit_time": None})
    return {"gate": "OPEN", "user": users[user_id]["name"]}


@app.post("/gate/exit")
def gate_exit(body: GateIn):
    if body.station not in STATIONS:
        raise HTTPException(400, "Unknown station")
    if ":" in body.token:
        return paper_exit(body.token, body.station)
    user_id = verify_token(body.token)

    j = open_journey(user_id)
    if not j:
        fraud_log.append({"user_id": user_id, "type": "exit_without_entry",
                          "station": body.station, "time": time.time()})
        raise HTTPException(403, "No entry record found")

    if body.station == j["entry"]:
        check_same_station_exit(user_id, body.station, j["entry_time"])
    fare = fare_between(j["entry"], body.station)
    users[user_id]["balance"] -= fare
    j.update({"exit": body.station, "fare": fare, "exit_time": time.time()})
    return {"gate": "OPEN", "fare": fare, "balance": users[user_id]["balance"]}


# ---------------------------------------------------------------- ML fraud scan
@app.get("/admin/fraud-scan")
def fraud_scan(demo: bool = False):
    """Scores completed journeys with the ML model. demo=true adds synthetic journeys for the dashboard."""
    try:
        import fraud_detector
    except ImportError:
        raise HTTPException(503, "Run: pip install scikit-learn numpy")
    result = fraud_detector.scan(journeys, include_demo=demo)
    result["rule_log"] = fraud_log[-50:]       # rule-based events from the gates
    return result


@app.get("/admin", include_in_schema=False)
def admin_page():
    return FileResponse(os.path.join(os.path.dirname(__file__), "admin.html"))


# ---------------------------------------------------------------- data for the ML step
@app.get("/admin/journeys")
def all_journeys():
    return {"journeys": journeys, "fraud_log": fraud_log}
