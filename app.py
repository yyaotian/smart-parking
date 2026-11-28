# ==============================================================================
# FILE: app.py
# UPGRADES:
#   - RapidOCR ONNX engine (~0.4s per scan instead of 10+ seconds)
#   - Preserves spaces on custom plates (e.g. "R U OK" stays "R U OK")
#   - Picks the largest text box (main plate number) & supports Japanese/English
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
DB_FILE = "parking.db"

# Initialize fast ONNX OCR engine once at startup
print("Loading RapidOCR fast engine...")
ocr_engine = RapidOCR()
print("RapidOCR ready!")


# ==============================================================================
# MALAYSIAN MALL PARKING FEE CALCULATOR
# ==============================================================================
def calculate_malaysia_mall_fee(parked_at_str):
    if not parked_at_str:
        return "0 mins", "RM 0.00"

    try:
        parked_dt = datetime.strptime(parked_at_str, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return "0 mins", "RM 0.00"

    now = datetime.now()
    diff = now - parked_dt
    total_minutes = max(0, int(diff.total_seconds() // 60))

    hours = total_minutes // 60
    mins = total_minutes % 60
    duration_text = f"{hours}h {mins}m" if hours > 0 else f"{mins} mins"

    if total_minutes <= 15:
        fee_text = "FREE (Grace Period)"
    else:
        billed_hours = math.ceil(total_minutes / 60)
        fee = 2.00 + max(0, billed_hours - 1) * 1.00
        fee_text = f"RM {fee:.2f}"

    return duration_text, fee_text


# ==============================================================================
# SMART LICENSE PLATE EXTRACTION (Sub-0.5s Speed + Ignores Center Logos/Crests)
# ==============================================================================
def format_plate_spacing(text):
    # 1. Insert space between letters and digits (e.g., "VAB1234" -> "VAB 1234")
    text = re.sub(r"([A-Z])(\d)", r"\1 \2", text)
    text = re.sub(r"(\d)([A-Z])", r"\1 \2", text)

    # 2. Separate single-letter prefixes merged onto common short words (e.g., "RYOU" -> "R YOU")
    text = re.sub(r"\b([A-Z])(YOU|ARE|OK|MY|THE|ME|WE|GO|NO|SO|TO)\b", r"\1 \2", text)

    # 3. Remove false single-letter logo readings sandwiched between a word and numbers
    #    (e.g., NY Yankees emblem between "EST" and "1903" -> "EST 1903")
    text = re.sub(r"\b([A-Z]{2,})\s+[A-Z]\s+(\d{2,})\b", r"\1 \2", text)

    return " ".join(text.split())


def extract_best_plate(img):
    # 1. Fast grayscale + auto-crop empty black background borders to speed up detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, cw, ch = cv2.boundingRect(coords)
        if cw > 80 and ch > 40:
            img = img[y:y+ch, x:x+cw]

    # 2. Resize to max 420px wide for ~0.35s CPU inference while keeping plate digits sharp
    h, w = img.shape[:2]
    if w > 420:
        scale = 420.0 / w
        img = cv2.resize(img, (420, int(h * scale)), interpolation=cv2.INTER_AREA)

    # 3. Run RapidOCR
    result, _ = ocr_engine(img)
    if not result:
        return None, "no text detected"

    scored_boxes = []
    debug_seen = []

    for item in result:
        box, raw_text, conf = item[0], str(item[1]), float(item[2])
        debug_seen.append(f"{raw_text} ({conf:.2f})")

        # Require higher confidence (0.60) so logos/emblems aren't misread as letters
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

        # Skip square emblem/logo boxes (single character whose width is >= height)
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

    # Sort by largest bounding box area first so main plate text wins over headers
    scored_boxes.sort(key=lambda b: b["area"], reverse=True)
    primary = scored_boxes[0]

    # Merge side-by-side boxes on the same horizontal row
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
# SQLITE DATABASE SETUP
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
                           (floor, zone, slot, plate, status, accessible, parked_at, camera_online) 
                           VALUES (?, ?, ?, NULL, 'available', ?, NULL, 1)""",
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
        duration, fee = calculate_malaysia_mall_fee(row["parked_at"]) if row["status"] == "occupied" else ("--", "--")
        short_time = row["parked_at"][11:16] if row["parked_at"] else None
        zone_slots[row["slot"]] = {
            "floor": row["floor"],
            "zone": row["zone"],
            "slot": row["slot"],
            "plate": row["plate"],
            "status": row["status"],
            "accessible": bool(row["accessible"]),
            "timestamp": short_time,
            "duration": duration,
            "fee": fee,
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
        return jsonify({
            "error": f"No clear plate found (OCR saw: {debug_info})."
        }), 422

    # Clear duplicate plate anywhere else (comparing space-normalized versions)
    norm_new = detected_plate.replace(" ", "")
    occupied_rows = conn.execute("SELECT floor, zone, slot, plate FROM slots WHERE status = 'occupied'").fetchall()
    for r in occupied_rows:
        if r["plate"] and r["plate"].replace(" ", "") == norm_new:
            conn.execute(
                "UPDATE slots SET plate = NULL, status = 'available', parked_at = NULL WHERE floor = ? AND zone = ? AND slot = ?",
                (r["floor"], r["zone"], r["slot"])
            )

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        "UPDATE slots SET plate = ?, status = 'occupied', parked_at = ? WHERE floor = ? AND zone = ? AND slot = ?",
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
        conn.execute(
            "UPDATE slots SET plate = NULL, status = 'available', parked_at = NULL WHERE floor = ? AND zone = ? AND slot = ?",
            (floor, zone, slot)
        )
        conn.commit()
        conn.close()
        return jsonify({"message": f"[{floor} Zone {zone}] Slot {slot} is now empty."})

    conn.close()
    return jsonify({"error": "Unsupported action"}), 400


@app.route("/api/camera-status", methods=["POST"])
def toggle_camera_status():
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


# Customer Search: Matches whether user types "R U OK" or "RUOK"
@app.route("/api/find-car", methods=["GET"])
def find_car():
    raw_plate = request.args.get("plate", "")
    search_clean = "".join(raw_plate.upper().split())

    if not search_clean:
        return jsonify({"found": False, "message": "Please enter a license plate."}), 400

    conn = get_db()
    rows = conn.execute("SELECT * FROM slots WHERE status = 'occupied'").fetchall()
    conn.close()

    for row in rows:
        if row["plate"] and "".join(row["plate"].upper().split()) == search_clean:
            duration, fee = calculate_malaysia_mall_fee(row["parked_at"])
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
                "duration": duration,
                "fee": fee
            })

    return jsonify({"found": False, "message": f"No vehicle found with plate '{raw_plate.upper()}' in B1 or B2."})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)