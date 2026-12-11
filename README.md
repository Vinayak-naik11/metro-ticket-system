# Metro Ticket System

A prototype metro ticketing system with a ticket kiosk, QR gates and an ML fraud detector.

## Two ways to use it

### 1. Website version (no install)
Open `index.html` in Chrome or Edge, or visit the GitHub Pages link of this repository.
Everything runs in the browser. Data stays on the device (browser storage).

- **Kiosk:** pick stations on the line, pay (simulated), get a paper ticket with a QR.
- **My account:** create a wallet account and top up. The QR changes every 25 seconds.
- **Gate:** paste a token, scan with the camera, or use Photo scan. Entry and exit are checked.
- **Fraud:** flags suspicious journeys (rule-based scoring in the browser).
- **Help:** staff tools for gate faults and manual exits.

### 2. Python version (backend + ML)
Folder: `backend/`

```
cd backend
python -m pip install -r requirements.txt
python fraud_detector.py          # trains the fraud model once
python -m uvicorn main:app --reload
```

Then open:
- http://127.0.0.1:8000        kiosk
- http://127.0.0.1:8000/gate   gate simulator
- http://127.0.0.1:8000/admin  fraud dashboard
- http://127.0.0.1:8000/docs   API

Set a real signing key before any real use: `set METRO_SECRET=your-long-random-key` (Windows).

## How it stays secure
- Account QR = account id + 30-second time window + HMAC signature. It rotates and works once.
- Paper tickets are signed, single-journey, valid from one station and expire in 3 hours.
- Gates log odd events (double entry, exit without entry, same-station exits) for the fraud model.

## Honest limits
- Payments are simulated. Real UPI/card needs a gateway such as Razorpay (test mode).
- The fraud model is trained on **simulated** journeys. Its near-perfect test score only shows that it
  learned the simulation rules, not real-world accuracy.
- The Python backend keeps data in memory and resets when restarted.
- The `/admin` pages have no login yet.
