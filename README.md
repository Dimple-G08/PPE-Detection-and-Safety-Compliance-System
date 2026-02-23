# PPE Detection and Safety Compliance System

A real-time AI-based system that monitors workplace safety by detecting whether individuals are wearing required Personal Protective Equipment (PPE) such as helmets and safety vests.

The system processes live video streams, detects violations using a YOLO-based object detection model, captures evidence screenshots, and triggers instant alerts.

---

 🚀 Features

- Real-time PPE detection using YOLO
- Live video stream processing
- Violation detection (helmet / safety vest absence)
- Automatic screenshot capture on violation
- Audio alert system
- WebSocket-based real-time notifications
- FastAPI backend for streaming and communication

---

 🧠 System Architecture

1. Video stream captured using OpenCV
2. Frames passed to YOLO model for detection
3. Detection logic identifies PPE compliance
4. On violation:
   - Screenshot captured
   - Audio alert triggered
   - Real-time alert sent via WebSocket

---

 🛠 Tech Stack

- Python
- YOLO (Ultralytics)
- OpenCV
- FastAPI
- WebSockets

---

 📦 Project Structure

```
app.py               # FastAPI entry point
detection.py         # PPE detection logic
alert_system.py      # Alert handling (audio + screenshots)
config.py            # Configuration settings
best.pt              # Trained model weights
requirements.txt     # Dependencies
```

---

 📊 Model Details

- YOLO-based object detection model
- Trained / fine-tuned on PPE dataset
- Detects:
  - Helmet
  - Safety Vest
  - Person


---

 ▶️ How to Run

1. Clone the repository
2. Install dependencies:

```
pip install -r requirements.txt
```

3. Run the application:

```
python app.py
```

4. Open the provided local server URL to start monitoring.

---

 ⚠️ Limitations

- Performance depends on camera resolution and lighting conditions
- Model accuracy depends on training dataset quality
- Currently designed for local deployment (not production cloud deployment)

---

 📌 Future Improvements

- Deploy as Docker container
- Add database logging of violations
- Add dashboard analytics
- Improve detection accuracy with larger dataset

---

📄 License

For educational and demonstration purposes.

For educational and demonstration purposes.

