# save as webcam_bridge.py (run in a second terminal while app.py is running)
import cv2
import requests

SERVER_URL = "http://127.0.0.1:5000/api/camera-upload-image"
FLOOR = "B1"
ZONE = "A"
SLOT = "18"

cap = cv2.VideoCapture(0)  # 0 = default USB/laptop webcam
print("Press SPACE to capture and scan plate | Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow(f"Live Camera - {FLOOR} Zone {ZONE} Slot {SLOT}", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord(" "):  # Spacebar snaps photo and sends to your app
        _, img_encoded = cv2.imencode(".jpg", frame)
        files = {"image": ("capture.jpg", img_encoded.tobytes(), "image/jpeg")}
        data = {"floor": FLOOR, "zone": ZONE, "slot": SLOT}
        res = requests.post(SERVER_URL, data=data, files=files)
        print("Server response:", res.json())

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()