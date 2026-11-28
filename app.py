# ==============================================================================
# FILE: app.py (PART 1 OF 2)
# FEATURES:
#   - Malaysian Mall Parking Fee + 15-Minute Exit Grace Period after Payment
#   - Overstay Difference Calculator (only charges extra hours if >15m after pay)
#   - Simulated Payment Endpoint (/api/pay-parking) saved permanently in SQLite
#   - RapidOCR Fast Engine (~0.4s) + Space Preservation + Logo Filtering
# ==============================================================================

import math
import re
import sqlite3
from datetime import datetime, timedelta
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from flask import Flask, render_template, request, jsonify, session, redirect, url_for

app = Flask(__name__)

# ------------------------------------------------------------------------------
# [EDIT HERE #1]: MANAGER PASSWORD & SECRET KEY
# ------------------------------------------------------------------------------
app.secret_key = "change-this-to-any-random-secret-phrase"
MANAGER_PASSWORD = "admin123"

# ------------------------------------------------------------------------------
# [EDIT HERE #2]: FLOORS, ZONES & SLOT LAYOUT
# ------------------------------------------------------------------------------
FLOORS = ["B1", "B2"]
ZONES = ["A", "B"]
FIRST_SLOT = 15
LAST_SLOT = 36
ACCESSIBLE_SLOTS = {24, 25, 26, 27}
EXIT_GRACE_MINUTES = 15
DB_FILE = "parking.db"

print("Loading RapidOCR fast engine...")
ocr_engine = RapidOCR()
print("RapidOCR ready!")


# ==============================================================================
# MALAYSIAN MALL FEE & 15-MINUTE EXIT GRACE PERIOD CALCULATOR
# ==============================================================================
def get_parking_billing(parked_at_str, paid_amount=0.0, paid_at_str=None):
    """
    Returns a dictionary with:
      - duration_text: e.g. "2h 15m"
      - total_fee: float total fee accrued so far
      - amount_due: float remaining to pay now (0.0 if within 15m exit grace)
      - fee_text: formatted display string
      - payment_status: "FREE_GRACE" | "UNPAID" | "PAID" | "OVERSTAY"
      - exit_seconds_left: remaining seconds in the 15-min exit grace period
    """
    if not parked_at_str:
        return {
            "duration_text": "0 mins",
            "total_fee": 0.0,
            "amount_due": 0.0,
            "fee_text": "RM 0.00",
            "payment_status": "FREE_GRACE",
            "exit_seconds_left": 0,
            "paid_amount": 0.0
        }

    try:
        parked_dt = datetime.strptime(parked_at_str, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return {
            "duration_text": "0 mins",
            "total_fee": 0.0,
            "amount_due": 0.0,
            "fee_text": "RM 0.00",
            "payment_status": "FREE_GRACE",
            "exit_seconds_left": 0,
            "paid_amount": 0.0
        }

    now = datetime.now()
    total_minutes = max(0, int((now - parked_dt).total_seconds() // 60))
    hours = total_minutes // 60
    mins = total_minutes % 60
    duration_text = f"{hours}h {mins}m" if hours > 0 else f"{mins} mins"

    # Calculate standard Malaysian mall fee for total elapsed time
    if total_minutes <= 15:
        total_fee = 0.0
    else:
        billed_hours = math.ceil(total_minutes / 60)
        total_fee = 2.00 + max(0, billed_hours - 1) * 1.00

    # Check if customer has already paid
    if paid_at_str:
        try:
            paid_dt = datetime.strptime(paid_at_str, "%Y-%m-%d %H:%M:%S")
            elapsed_since_pay = (now - paid_dt).total_seconds()
            grace_total_seconds = EXIT_GRACE_MINUTES * 60

            if elapsed_since_pay <= grace_total_seconds:
                seconds_left = max(0, int(grace_total_seconds - elapsed_since_pay))
                return {
                    "duration_text": duration_text,
                    "total_fee": total_fee,
                    "amount_due": 0.0,
                    "fee_text": f"PAID (RM {paid_amount:.2f})",
                    "payment_status": "PAID",
                    "exit_seconds_left": seconds_left,
                    "paid_amount": paid_amount
                }
            else:
                # Overstayed the 15-minute exit grace period: charge only the difference
                extra_due = max(0.0, total_fee - paid_amount)
                if extra_due == 0.0:
                    # Still within the same billed hour even after 15 mins
                    return {
                        "duration_text": duration_text,
                        "total_fee": total_fee,
                        "amount_due": 0.0,
                        "fee_text": f"PAID (RM {paid_amount:.2f})",
                        "payment_status": "PAID",
                        "exit_seconds_left": 0,
                        "paid_amount": paid_amount
                    }
                return {
                    "duration_text": duration_text,
                    "total_fee": total_fee,
                    "amount_due": extra_due,
                    "fee_text": f"Overstay +RM {extra_due:.2f}",
                    "payment_status": "OVERSTAY",
                    "exit_seconds_left": 0,
                    "paid_amount": paid_amount
                }
        except ValueError:
            pass

    # Not paid yet
    if total_fee == 0.0:
        return {
            "duration_text": duration_text,
            "total_fee": 0.0,
            "amount_due": 0.0,
            "fee_text": "FREE (1st 15m)",
            "payment_status": "FREE_GRACE",
            "exit_seconds_left": 0,
            "paid_amount": 0.0
        }

    return {
        "duration_text": duration_text,
        "total_fee": total_fee,
        "amount_due": total_fee,
        "fee_text": f"RM {total_fee:.2f}",
        "payment_status": "UNPAID",
        "exit_seconds_left": 0,
        "paid_amount": 0.0
    }


# ==============================================================================
# SMART LICENSE PLATE EXTRACTION (Fast + Preserves Spaces + Ignores Center Logos)
# ==============================================================================
def format_plate_spacing(text):
    text = re.sub(r"([A-Z])(\d)", r"\1 \2", text)
    text = re.sub(r"(\d)([A-Z])", r"\1 \2", text)
    text = re.sub(r"\b([A-Z])(YOU|ARE|OK|MY|THE|ME|WE|GO|NO|SO|TO)\b", r"\1 \2", text)
    text = re.sub(r"\b([A-Z]{2,})\s+[A-Z]\s+(\d{2,})\b", r"\1 \2", text)
    return " ".join(text.split())


def extract_best_plate(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, cw, ch = cv2.boundingRect(coords)
        if cw > 80 and ch > 40:
            img = img[y:y+ch, x:x+cw]

    h, w = img.shape[:2]
    if w > 420:
        scale = 420.0 / w
        img = cv2.resize(img, (420, int(h * scale)), interpolation=cv2.INTER_AREA)

    result, _ = ocr_engine(img)
    if not result:
        return None, "no text detected"

    scored_boxes = []
    debug_seen = []

    for item in result:
        box, raw_text, conf = item[0], str(item[1]), float(item[2])
        debug_seen.append(f"{raw_text} ({conf:.2f})")

        if conf < 0.60:
            continue

        cleaned = re.sub(r"[^A-Z0-9\s\-\u3040-\u30FF\u4E00-\u9FAF]", "", raw_text.upper())
        cleaned = " ".join(cleaned.split()).strip("-")
        if not cleaned:
            continue

        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        box_w = max(xs) - min(xs)
        box_h = max(ys) - min(ys)
        box_area = box_w * box_h
        center_y = sum(ys) / 4.0

        if len(cleaned) == 1 and box_w >= box_h * 0.95:
            continue

        scored_boxes.append({
            "text": cleaned,
            "area": box_area,
            "conf": conf,
            "center_y": center_y,
            "min_x": min(xs)
        })

    if not scored_boxes:
        return None, ", ".join(debug_seen)

    scored_boxes.sort(key=lambda b: b["area"], reverse=True)
    primary = scored_boxes[0]

    same_row = [
        b for b in scored_boxes
        if abs(b["center_y"] - primary["center_y"]) < 24 and b["area"] > primary["area"] * 0.25
    ]
    if len(same_row) > 1:
        same_row.sort(key=lambda b: b["min_x"])
        merged = " ".join(b["text"] for b in same_row)
        merged = format_plate_spacing(merged)
        if len(merged) <= 14:
            return merged, ", ".join(debug_seen)

    return format_plate_spacing(primary["text"]), ", ".join(debug_seen)


# ==============================================================================
# SQLITE DATABASE SETUP (Includes paid_amount & paid_at columns)
# ==============================================================================
def get_db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS slots (
            floor TEXT NOT NULL,
            zone TEXT NOT NULL,
            slot INTEGER NOT NULL,
            plate TEXT,
            status TEXT NOT NULL,
            accessible INTEGER NOT NULL,
            parked_at TEXT,
            camera_online INTEGER NOT NULL DEFAULT 1,
            paid_amount REAL NOT NULL DEFAULT 0.0,
            paid_at TEXT,
            PRIMARY KEY (floor, zone, slot)
        )
    """)

    cursor.execute("SELECT COUNT(*) FROM slots")
    if cursor.fetchone()[0] == 0:
        for fl in FLOORS:
            for zn in ZONES:
                for slot_num in range(FIRST_SLOT, LAST_SLOT + 1):
                    is_oku = 1 if slot_num in ACCESSIBLE_SLOTS else 0
                    cursor.execute(
                        """INSERT INTO slots 
                           (floor, zone, slot, plate, status, accessible, parked_at, camera_online, paid_amount, paid_at) 
                           VALUES (?, ?, ?, NULL, 'available', ?, NULL, 1, 0.0, NULL)""",
                        (fl, zn, slot_num, is_oku)
                    )

        now = datetime.now()
        sample_cars = [
            ("VAB 1234", "B1", "A", 18, 45),
            ("WXY 9876", "B1", "A", 31, 135),
            ("JDT 8888", "B1", "B", 20, 10),
            ("BMA 4521", "B2", "A", 24, 190),
            ("PNG 7711", "B2", "B", 29, 75),
        ]
        for plate, fl, zn, sl, mins_ago in sample_cars:
            t_str = (now - timedelta(minutes=mins_ago)).strftime("%Y-%m-%d %H:%M:%S")
            cursor.execute(
                "UPDATE slots SET plate = ?, status = 'occupied', parked_at = ? WHERE floor = ? AND zone = ? AND slot = ?",
                (plate, t_str, fl, zn, sl)
            )

    conn.commit()
    conn.close()


init_db()


# ==============================================================================
# PAGE ROUTES & MANAGER AUTHENTICATION
# ==============================================================================
@app.route("/")
def customer_app():
    return render_template("index.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        if request.form.get("password", "") == MANAGER_PASSWORD:
            session["manager_logged_in"] = True
            return redirect(url_for("manager_app"))
        error = "Incorrect password. Please try again."
    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.pop("manager_logged_in", None)
    return redirect(url_for("login"))


@app.route("/manager")
def manager_app():
    if not session.get("manager_logged_in"):
        return redirect(url_for("login"))
    return render_template("manager.html")


# ==============================================================================
# SHARED API ENDPOINTS
# ==============================================================================
@app.route("/api/slots", methods=["GET"])
def get_slots():
    floor = request.args.get("floor", "B1").upper()
    zone = request.args.get("zone", "A").upper()

    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM slots WHERE floor = ? AND zone = ? ORDER BY slot ASC",
        (floor, zone)
    ).fetchall()
    all_rows = conn.execute("SELECT status, accessible, camera_online FROM slots").fetchall()
    conn.close()

    zone_slots = {}
    for row in rows:
        if row["status"] == "occupied":
            billing = get_parking_billing(row["parked_at"], row["paid_amount"], row["paid_at"])
        else:
            billing = {
                "duration_text": "--",
                "total_fee": 0.0,
                "amount_due": 0.0,
                "fee_text": "--",
                "payment_status": "NONE",
                "exit_seconds_left": 0,
                "paid_amount": 0.0
            }

        short_time = row["parked_at"][11:16] if row["parked_at"] else None
        zone_slots[row["slot"]] = {
            "floor": row["floor"],
            "zone": row["zone"],
            "slot": row["slot"],
            "plate": row["plate"],
            "status": row["status"],
            "accessible": bool(row["accessible"]),
            "timestamp": short_time,
            "duration": billing["duration_text"],
            "fee": billing["fee_text"],
            "amount_due": billing["amount_due"],
            "payment_status": billing["payment_status"],
            "exit_seconds_left": billing["exit_seconds_left"],
            "camera_online": bool(row["camera_online"])
        }

    summary = {
        "total_bays": len(all_rows),
        "available_bays": sum(1 for r in all_rows if r["status"] == "available"),
        "occupied_bays": sum(1 for r in all_rows if r["status"] == "occupied"),
        "oku_free": sum(1 for r in all_rows if r["status"] == "available" and r["accessible"] == 1),
        "oku_total": sum(1 for r in all_rows if r["accessible"] == 1),
        "cameras_online": sum(1 for r in all_rows if r["camera_online"] == 1),
        "cameras_offline": sum(1 for r in all_rows if r["camera_online"] == 0),
    }

    return jsonify({"slots": zone_slots, "summary": summary})


# Customer Instant Payment Endpoint (Marks car PAID + starts 15:00 exit grace period)
@app.route("/api/pay-parking", methods=["POST"])
def pay_parking():
    data = request.get_json()
    floor = data.get("floor", "").upper()
    zone = data.get("zone", "").upper()
    slot = int(data.get("slot", 0))
    method = data.get("method", "TnG eWallet")

    conn = get_db()
    row = conn.execute(
        "SELECT * FROM slots WHERE floor = ? AND zone = ? AND slot = ? AND status = 'occupied'",
        (floor, zone, slot)
    ).fetchone()

    if not row:
        conn.close()
        return jsonify({"error": "Vehicle not found in that bay."}), 404

    billing = get_parking_billing(row["parked_at"], row["paid_amount"], row["paid_at"])
    amount_to_charge = billing["amount_due"]

    if amount_to_charge <= 0:
        conn.close()
        return jsonify({"error": "No payment due for this vehicle right now."}), 400

    new_paid_total = round(row["paid_amount"] + amount_to_charge, 2)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn.execute(
        "UPDATE slots SET paid_amount = ?, paid_at = ? WHERE floor = ? AND zone = ? AND slot = ?",
        (new_paid_total, now_str, floor, zone, slot)
    )
    conn.commit()
    conn.close()

    return jsonify({
        "success": True,
        "plate": row["plate"],
        "method": method,
        "amount_paid": f"RM {amount_to_charge:.2f}",
        "total_paid": f"RM {new_paid_total:.2f}",
        "exit_seconds_left": EXIT_GRACE_MINUTES * 60,
        "receipt_no": f"RCP-{datetime.now().strftime('%H%M%S')}-{slot}"
    })


@app.route("/api/camera-upload-image", methods=["POST"])
def camera_upload_image():
    floor = request.form.get("floor", "B1").upper()
    zone = request.form.get("zone", "A").upper()
    slot = int(request.form.get("slot"))

    if "image" not in request.files or request.files["image"].filename == "":
        return jsonify({"error": "Please select an image file first."}), 400

    conn = get_db()
    existing = conn.execute(
        "SELECT * FROM slots WHERE floor = ? AND zone = ? AND slot = ?",
        (floor, zone, slot)
    ).fetchone()

    if not existing:
        conn.close()
        return jsonify({"error": "Invalid floor, zone, or slot"}), 400

    if existing["camera_online"] == 0:
        conn.close()
        return jsonify({"error": f"Camera {floor}-Z{zone} #{slot} is OFFLINE! Set it online first."}), 409

    file_bytes = np.frombuffer(request.files["image"].read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        conn.close()
        return jsonify({"error": "Could not read image file."}), 400

    detected_plate, debug_info = extract_best_plate(img)

    if not detected_plate:
        conn.close()
        return jsonify({"error": f"No clear plate found (OCR saw: {debug_info})."}), 422

    # Clear duplicate plate anywhere else & reset payment state
    norm_new = detected_plate.replace(" ", "")
    occupied_rows = conn.execute("SELECT floor, zone, slot, plate FROM slots WHERE status = 'occupied'").fetchall()
    for r in occupied_rows:
        if r["plate"] and r["plate"].replace(" ", "") == norm_new:
            conn.execute(
                """UPDATE slots SET plate = NULL, status = 'available', parked_at = NULL, 
                   paid_amount = 0.0, paid_at = NULL WHERE floor = ? AND zone = ? AND slot = ?""",
                (r["floor"], r["zone"], r["slot"])
            )

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        """UPDATE slots SET plate = ?, status = 'occupied', parked_at = ?, 
           paid_amount = 0.0, paid_at = NULL WHERE floor = ? AND zone = ? AND slot = ?""",
        (detected_plate, now_str, floor, zone, slot)
    )
    conn.commit()
    conn.close()

    return jsonify({
        "plate": detected_plate,
        "message": f"[{floor} Zone {zone} • Camera {slot}] Detected '{detected_plate}' and parked car!"
    })


@app.route("/api/camera-scan", methods=["POST"])
def camera_scan():
    if not session.get("manager_logged_in"):
        return jsonify({"error": "Unauthorized. Manager login required."}), 401
    
    data = request.get_json()
    floor = data.get("floor", "B1").upper()
    zone = data.get("zone", "A").upper()
    slot = int(data.get("slot"))
    action = data.get("action", "leave")

    conn = get_db()
    existing = conn.execute(
        "SELECT * FROM slots WHERE floor = ? AND zone = ? AND slot = ?",
        (floor, zone, slot)
    ).fetchone()

    if not existing:
        conn.close()
        return jsonify({"error": "Invalid floor, zone, or slot"}), 400

    if existing["camera_online"] == 0:
        conn.close()
        return jsonify({"error": f"Camera {floor}-Z{zone} #{slot} is OFFLINE! Set it online first."}), 409

    if action == "leave":
        # Reset slot and clear payment fields cleanly for the next shopper
        conn.execute(
            """UPDATE slots SET plate = NULL, status = 'available', parked_at = NULL, 
               paid_amount = 0.0, paid_at = NULL WHERE floor = ? AND zone = ? AND slot = ?""",
            (floor, zone, slot)
        )
        conn.commit()
        conn.close()
        return jsonify({"message": f"[{floor} Zone {zone}] Slot {slot} cleared & reset for next shopper."})

    conn.close()
    return jsonify({"error": "Unsupported action"}), 400


@app.route("/api/camera-status", methods=["POST"])
def toggle_camera_status():
    if not session.get("manager_logged_in"):
        return jsonify({"error": "Unauthorized. Manager login required."}), 401

    data = request.get_json()
    floor = data.get("floor", "B1").upper()
    zone = data.get("zone", "A").upper()
    slot = int(data.get("slot"))

    conn = get_db()
    row = conn.execute(
        "SELECT camera_online FROM slots WHERE floor = ? AND zone = ? AND slot = ?",
        (floor, zone, slot)
    ).fetchone()

    if not row:
        conn.close()
        return jsonify({"error": "Slot not found"}), 404

    new_status = 0 if row["camera_online"] == 1 else 1
    conn.execute(
        "UPDATE slots SET camera_online = ? WHERE floor = ? AND zone = ? AND slot = ?",
        (new_status, floor, zone, slot)
    )
    conn.commit()
    conn.close()

    state_label = "ONLINE" if new_status == 1 else "OFFLINE"
    return jsonify({
        "camera_online": bool(new_status),
        "message": f"Camera [{floor} Zone {zone} • Slot {slot}] is now {state_label}."
    })


@app.route("/api/find-car", methods=["GET"])
def find_car():
    raw_plate = request.args.get("plate", "")
    search_clean = "".join(raw_plate.upper().split())

    if not search_clean:
        return jsonify({"found": False, "message": "Please enter a license plate or number."}), 400

    conn = get_db()
    rows = conn.execute("SELECT * FROM slots WHERE status = 'occupied'").fetchall()
    conn.close()

    matches = []

    for row in rows:
        if not row["plate"]:
            continue

        stored_clean = "".join(row["plate"].upper().split())
        stored_digits = "".join(ch for ch in stored_clean if ch.isdigit())

        # 1. Exact full plate match (e.g., "BMT 2829" or "BMT2829")
        if stored_clean == search_clean:
            matches = [row]
            break

        # 2. Digits-only match (e.g., user typed "2829" and plate is "BMT 2829")
        if search_clean.isdigit() and len(search_clean) >= 2 and stored_digits == search_clean:
            matches.append(row)

    # If multiple cars have the exact same digits (e.g., BMT 2829 and WXY 2829), ask for full plate
    if len(matches) > 1:
        return jsonify({
            "found": False,
            "message": f"Multiple vehicles end with '{search_clean}'. Please enter your full license plate (letters + numbers)."
        })

    if len(matches) == 1:
        row = matches[0]
        billing = get_parking_billing(row["parked_at"], row["paid_amount"], row["paid_at"])
        row_name = "Top Row (Near Lift/Entrance)" if row["slot"] <= 25 else "Bottom Row"
        short_time = row["parked_at"][11:16] if row["parked_at"] else "--"
        return jsonify({
            "found": True,
            "floor": row["floor"],
            "zone": row["zone"],
            "slot": row["slot"],
            "plate": row["plate"],
            "row": row_name,
            "timestamp": short_time,
            "duration": billing["duration_text"],
            "fee": billing["fee_text"],
            "amount_due": billing["amount_due"],
            "payment_status": billing["payment_status"],
            "exit_seconds_left": billing["exit_seconds_left"]
        })

    return jsonify({"found": False, "message": f"No vehicle found matching '{raw_plate.upper()}' in B1 or B2."})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)