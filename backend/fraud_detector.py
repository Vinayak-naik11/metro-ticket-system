"""
Metro fraud detector (step 5)

Train and evaluate:   python fraud_detector.py
Used by the backend:  GET /admin/fraud-scan   (see main.py)

Install:  pip install scikit-learn numpy

How it works
- There is no real metro data, so we GENERATE realistic journeys (normal + 5 kinds of fraud).
- Each journey becomes 8 numeric features (speed, duration, gap since last exit, trips today ...).
- Model A: RandomForest (supervised, uses the fraud labels). Used for scanning.
- Model B: IsolationForest (unsupervised, no labels). Shown for comparison, because a real
  metro would not have labelled fraud to start with.
"""
import os
import random
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
import joblib

STATIONS = ["Majestic", "Cubbon Park", "MG Road", "Trinity", "Indiranagar", "Baiyappanahalli"]
BASE_FARE, PER_STOP_FARE = 10, 5
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fraud_model.joblib")
FEATURES = ["stops", "duration_min", "min_per_stop", "same_station",
            "gap_min", "trips_today", "entry_hour", "fare"]
DAY0 = 1_780_000_000 - (1_780_000_000 % 86400)       # an arbitrary midnight (UTC)


# ------------------------------------------------------------------ data generation
def _journey(uid, day, hour, origin, stops, duration_s, label=0, kind="normal"):
    dest = max(0, min(len(STATIONS) - 1, origin + stops)) if stops else origin
    entry_t = DAY0 + day * 86400 + hour * 3600
    return {"user_id": uid, "entry": STATIONS[origin], "exit": STATIONS[dest],
            "fare": BASE_FARE + PER_STOP_FARE * abs(dest - origin),
            "entry_time": entry_t, "exit_time": entry_t + duration_s,
            "label": label, "kind": kind}


def _normal_trip(uid, day, hour, rng):
    stops = rng.randint(1, 5)
    origin = rng.randint(0, len(STATIONS) - 1 - stops)
    dur = stops * rng.uniform(70, 260) + rng.uniform(60, 420)
    if rng.random() < 0.04:                       # rare service delay / long walk inside the station
        dur += rng.uniform(1800, 5400)
    return _journey(uid, day, hour + rng.random() * 0.8, origin, stops, dur)


def generate_journeys(n_users=400, days=5, fraud_rate=0.04, seed=0):
    rng = random.Random(seed)
    out = []
    for u in range(n_users):
        uid = f"u{seed}_{u}"
        for day in range(days):
            if rng.random() < 0.85:
                out.append(_normal_trip(uid, day, rng.randint(7, 9), rng))
            if rng.random() < 0.85:
                out.append(_normal_trip(uid, day, rng.randint(17, 19), rng))
            if rng.random() < 0.15:
                out.append(_normal_trip(uid, day, rng.randint(11, 15), rng))
            if rng.random() < 0.05 and out:               # quick legitimate transfer
                prev = out[-1]
                t = _normal_trip(uid, day, 8, rng)
                t["entry_time"] = prev["exit_time"] + rng.uniform(120, 900)
                t["exit_time"] = t["entry_time"] + rng.uniform(300, 900)
                out.append(t)

    kinds = ["impossible_speed", "long_stay", "rapid_reentry", "high_frequency", "same_station_loop"]
    n_events = int(len(out) * fraud_rate)
    weights = [3, 2, 3, 1, 1]                      # burst types are rarer
    for i in range(n_events):
        kind = rng.choices(kinds, weights)[0]
        uid, day = f"f{seed}_{i}", rng.randint(0, days - 1)
        o = rng.randint(0, 2)
        if kind == "impossible_speed":            # 3-5 stops in under 1.5 minutes
            out.append(_journey(uid, day, rng.randint(7, 20), o, rng.randint(3, 5),
                                rng.uniform(25, 200), 1, kind))
        elif kind == "long_stay":                 # inside the network 3-10 hours
            out.append(_journey(uid, day, rng.randint(7, 12), o, rng.randint(1, 3),
                                rng.uniform(2.5 * 3600, 10 * 3600), 1, kind))
        elif kind == "rapid_reentry":             # ticket passed back to a friend
            first = _normal_trip(uid, day, 8, rng)
            out.append(first)
            gap = rng.uniform(5, 200)
            second = _journey(uid, day, 8, o, rng.randint(1, 3), rng.uniform(300, 700), 1, kind)
            second["entry_time"] = first["exit_time"] + gap
            second["exit_time"] = second["entry_time"] + rng.uniform(300, 700)
            out.append(second)
        elif kind == "high_frequency":            # many short trips in one day
            for k in range(rng.randint(12, 18)):
                out.append(_journey(uid, day, 7 + k * 0.6, rng.randint(0, 3), rng.randint(1, 2),
                                    rng.uniform(200, 400), 1, kind))
        else:                                     # in-and-out at the same station, repeatedly
            for k in range(rng.randint(3, 6)):
                out.append(_journey(uid, day, 9 + k * 0.1, o, 0, rng.uniform(60, 250), 1, kind))
    return out


# ------------------------------------------------------------------ features
def build_features(journeys):
    """Returns (X, journeys_used). Only completed journeys (with an exit) are scored."""
    done = [j for j in journeys if j.get("exit") and j.get("exit_time")]
    done.sort(key=lambda j: (j["user_id"], j["entry_time"]))
    rows, used = [], []
    prev_exit, prev_user, trips_today, cur_day = None, None, 0, None
    for j in done:
        day = int(j["entry_time"] // 86400)
        if j["user_id"] != prev_user:
            prev_exit, trips_today, cur_day = None, 0, day
        if day != cur_day:
            trips_today, cur_day = 0, day
        trips_today += 1
        stops = abs(STATIONS.index(j["exit"]) - STATIONS.index(j["entry"]))
        dur_min = (j["exit_time"] - j["entry_time"]) / 60
        gap = 1440 if prev_exit is None else min(1440, max(0, (j["entry_time"] - prev_exit) / 60))
        hour = (j["entry_time"] % 86400) / 3600
        rows.append([stops, dur_min, dur_min / max(stops, 1), int(stops == 0),
                     gap, trips_today, hour, j["fare"]])
        used.append(j)
        prev_exit, prev_user = j["exit_time"], j["user_id"]
    return np.array(rows, dtype=float), used


def explain(f):
    """Plain-English reason for a flagged journey (f is one feature row)."""
    stops, dur, per_stop, same, gap, trips, hour, fare = f
    if stops >= 2 and per_stop < 1.25:
        return "Travelled too fast between stations (impossible speed)"
    if dur > 180:
        return "Unusually long time inside the network (lost or shared ticket?)"
    if gap < 4:
        return "Re-entered seconds after exiting (possible ticket pass-back)"
    if trips > 8:
        return "Too many trips in one day"
    if same:
        return "Repeated exits at the station of entry"
    return "Unusual pattern compared with normal journeys"


# ------------------------------------------------------------------ training
def train(verbose=True):
    data = generate_journeys(seed=0)
    X, used = build_features(data)
    y = np.array([j["label"] for j in used])
    groups = np.array([j["user_id"] for j in used])          # split by user: no leakage
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=1).split(X, y, groups))
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=0)
    rf.fit(Xtr, ytr)
    pred = rf.predict(Xte)

    iso = IsolationForest(n_estimators=200, contamination=float(y.mean()), random_state=0)
    iso.fit(Xtr)                                       # note: no labels used
    iso_pred = (iso.predict(Xte) == -1).astype(int)

    if verbose:
        print(f"Journeys: {len(y)}  |  fraud: {int(y.sum())} ({y.mean():.1%})")
        print("\n=== RandomForest (supervised) ===")
        print(classification_report(yte, pred, target_names=["normal", "fraud"], digits=3))
        print("Confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(yte, pred))
        print("\n=== IsolationForest (unsupervised, no labels) ===")
        print(classification_report(yte, iso_pred, target_names=["normal", "fraud"], digits=3))
        print("Feature importance (RandomForest):")
        for name, imp in sorted(zip(FEATURES, rf.feature_importances_), key=lambda t: -t[1]):
            print(f"  {name:14s} {imp:.3f}")
    joblib.dump(rf, MODEL_PATH)
    return rf


_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else train(verbose=False)
    return _model


# ------------------------------------------------------------------ used by the backend
def scan(journeys, include_demo=False):
    demo = []
    if include_demo:
        demo = generate_journeys(n_users=60, days=3, fraud_rate=0.03, seed=99)
        for j in demo:
            j["is_demo"] = True
    X, used = build_features(list(journeys) + demo)
    if len(used) == 0:
        return {"checked": 0, "flagged": [], "note": "No completed journeys yet"}
    proba = get_model().predict_proba(X)[:, 1]
    flagged = []
    for row, j, p in zip(X, used, proba):
        if p >= 0.5:
            flagged.append({"user_id": j["user_id"], "from": j["entry"], "to": j["exit"],
                            "duration_min": round(float(row[1]), 1), "fare": j["fare"],
                            "risk": round(float(p), 2), "reason": explain(row),
                            "demo": bool(j.get("is_demo"))})
    flagged.sort(key=lambda r: -r["risk"])
    return {"checked": len(used), "flagged_count": len(flagged), "flagged": flagged[:100]}


if __name__ == "__main__":
    train()
    print("\nModel saved to", MODEL_PATH)
