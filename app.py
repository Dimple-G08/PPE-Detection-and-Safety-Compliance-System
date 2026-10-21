import argparse
import cv2
from ultralytics import YOLO
import numpy as np
import time
import threading
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from datetime import datetime
import os
import json
import pandas as pd
from config import *

class ConnectionManager:
    def __init__(self):
        self.active_connections = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        for connection in list(self.active_connections):
            try:
                await connection.send_text(message)
            except Exception:
                pass

class PPEAlertSystem:
    def __init__(self, enable_sound=ENABLE_SOUND, alert_cooldown=ALERT_COOLDOWN, sound_file_path=SOUND_FILE_PATH):
        self.enable_sound = enable_sound
        self.alert_cooldown = alert_cooldown
        self.sound_file_path = sound_file_path
        self.last_alert_time = {}
        self.alert_active = False
        self.alert_callback = None
        self.violation_stats = {
            'hardhat': 0,
            'mask': 0,
            'safety_vest': 0,
            'total': 0
        }
        self.seen_violations = {
            'hardhat': set(),
            'mask': set(),
            'safety_vest': set()
        }
        self.active_violations = {
            'hardhat': set(),
            'mask': set(),
            'safety_vest': set()
        }
        self.violation_log = []

    def check_ppe_violations(self, results, class_names):
        self.active_violations = {
            'hardhat': set(),
            'mask': set(),
            'safety_vest': set()
        }
        
        violations = {
            'persons_without_hardhat': [],
            'persons_without_mask': [],
            'persons_without_safety_vest': [],
            'total_violations': 0
        }
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
                
            for box in boxes:
                cls_id = int(box.cls)
                class_name = class_names[cls_id]
                conf = float(box.conf)
                bbox = [int(x) for x in box.xyxy[0]]
                
                track_id = int(box.id) if (hasattr(box, 'id') and box.id is not None) else None
                if track_id is None:
                    track_id = abs(hash((bbox[0] // 40, bbox[1] // 40, class_name))) % 10000
                
                if class_name in ['NO-Hardhat', 'NO-Mask', 'NO-Safety Vest'] and conf > CONFIDENCE_THRESHOLD:
                    violation_map = {
                        'NO-Hardhat': 'hardhat',
                        'NO-Mask': 'mask',
                        'NO-Safety Vest': 'safety_vest'
                    }
                    violation_type = violation_map[class_name]
                    
                    self.active_violations[violation_type].add(track_id)
                    
                    if track_id not in self.seen_violations[violation_type]:
                        self.seen_violations[violation_type].add(track_id)
                        self.violation_stats[violation_type] += 1
                        self.violation_stats['total'] += 1
                        new_log = {
                            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            'violation_type': violation_type,
                            'count': 1,
                            'person_id': track_id
                        }
                        self.violation_log.append(new_log)
                        
                        if self.alert_callback:
                            message = json.dumps({
                                "type": "violation",
                                "data": new_log
                            })
                            self.alert_callback(message)
                    
                    violations[f'persons_without_{violation_type}'].append({
                        'bbox': bbox,
                        'confidence': conf,
                        'id': track_id
                    })
        
        for v_type in ['hardhat', 'mask', 'safety_vest']:
            violations['total_violations'] += len(self.active_violations[v_type])
        
        if self.alert_callback and violations['total_violations'] > 0:
            stats_message = json.dumps({
                "type": "stats",
                "stats": self.violation_stats
            })
            self.alert_callback(stats_message)
        
        return violations

    def should_trigger_alert(self, violation_type):
        current_time = time.time()
        if violation_type not in self.last_alert_time:
            self.last_alert_time[violation_type] = current_time
            return True
        if current_time - self.last_alert_time[violation_type] >= self.alert_cooldown:
            self.last_alert_time[violation_type] = current_time
            return True
        return False

    def show_visual_alert(self, frame, violations):
        if violations['total_violations'] > 0:
            card_height = ALERT_CARD_LINE_HEIGHT * ALERT_CARD_NUM_LINES + 20
            overlay = frame.copy()
            cv2.rectangle(overlay, (ALERT_CARD_START_X + 3, ALERT_CARD_START_Y + 3), 
                          (ALERT_CARD_START_X + ALERT_CARD_WIDTH + 3, ALERT_CARD_START_Y + card_height + 3), 
                          ALERT_CARD_SHADOW_COLOR, -1)
            cv2.rectangle(overlay, (ALERT_CARD_START_X, ALERT_CARD_START_Y), 
                          (ALERT_CARD_START_X + ALERT_CARD_WIDTH, ALERT_CARD_START_Y + card_height), 
                          ALERT_CARD_BG_COLOR, -1)
            cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, frame)

            cv2.rectangle(frame, (ALERT_CARD_START_X, ALERT_CARD_START_Y), 
                          (ALERT_CARD_START_X + ALERT_CARD_WIDTH, ALERT_CARD_START_Y + card_height), 
                          ALERT_CARD_BORDER_COLOR, 1, lineType=cv2.LINE_AA)

            icon_x, icon_y = ALERT_CARD_START_X + 10, ALERT_CARD_START_Y + 15
            cv2.polylines(frame, [np.array([[icon_x, icon_y], 
                                            [icon_x + 10, icon_y], 
                                            [icon_x + 5, icon_y - 10]])], 
                          True, ALERT_CARD_ACCENT_COLOR, 1, lineType=cv2.LINE_AA)
            cv2.putText(frame, "!", (icon_x + 4, icon_y - 2), getattr(cv2, ALERT_CARD_FONT), 
                        0.4, ALERT_CARD_ACCENT_COLOR, 1, lineType=cv2.LINE_AA)

            header_text = "PPE Violations"
            cv2.putText(frame, header_text, (ALERT_CARD_START_X + 25, ALERT_CARD_START_Y + 15), 
                        getattr(cv2, ALERT_CARD_FONT), ALERT_CARD_FONT_SCALE, ALERT_CARD_TEXT_COLOR, ALERT_CARD_THICKNESS, lineType=cv2.LINE_AA)

            rows = [
                (f"No Hardhat: {len(violations['persons_without_hardhat'])}"),
                (f"No Mask: {len(violations['persons_without_mask'])}"),
                (f"No Vest: {len(violations['persons_without_safety_vest'])}"),
                (f"Total: {violations['total_violations']}")
            ]

            for i, text in enumerate(rows):
                y = ALERT_CARD_START_Y + 35 + i * ALERT_CARD_LINE_HEIGHT
                cv2.putText(frame, text, (ALERT_CARD_START_X + 10, y), 
                            getattr(cv2, ALERT_CARD_FONT), ALERT_CARD_FONT_SCALE, ALERT_CARD_TEXT_COLOR, ALERT_CARD_THICKNESS, lineType=cv2.LINE_AA)
        return frame

    def log_violation(self, violations):
        if violations['total_violations'] > 0:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_entry = f"[{timestamp}] PPE Violations Detected:\n"
            if violations['persons_without_hardhat']:
                log_entry += f" - Missing Hardhat: {len(violations['persons_without_hardhat'])} persons\n"
            if violations['persons_without_mask']:
                log_entry += f" - Missing Mask: {len(violations['persons_without_mask'])} persons\n"
            if violations['persons_without_safety_vest']:
                log_entry += f" - Missing Safety Vest: {len(violations['persons_without_safety_vest'])} persons\n"
            log_entry += f" - Total Violations: {violations['total_violations']}\n\n"
            try:
                with open('ppe_violations.log', 'a') as log_file:
                    log_file.write(log_entry)
            except Exception as e:
                print(f"Error writing to log file: {e}")
            return log_entry
        return ""

    def trigger_alert(self, frame, violations):
        if violations['total_violations'] > 0:
            frame = self.show_visual_alert(frame, violations)
            should_alert = False
            if violations['persons_without_hardhat'] and self.should_trigger_alert('hardhat'):
                should_alert = True
            if violations['persons_without_mask'] and self.should_trigger_alert('mask'):
                should_alert = True
            if violations['persons_without_safety_vest'] and self.should_trigger_alert('safety_vest'):
                should_alert = True
            
            if should_alert:
                log_entry = self.log_violation(violations)
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                screenshot_path = f"/screenshots/{timestamp}.jpg"
                cv2.imwrite(screenshot_path[1:], frame)
                if self.alert_callback:
                    message = json.dumps({
                        "type": "alert",
                        "log": log_entry,
                        "image": screenshot_path
                    })
                    self.alert_callback(message)
                print(f"⚠️ PPE VIOLATION ALERT! - {violations['total_violations']} violations detected")
        return frame

    def cleanup(self):
        pass

def parse_arguments():
    parser = argparse.ArgumentParser(description="PPE Detection using YOLO with Alert System on FastAPI")
    parser.add_argument('--source', type=str, default='sample.mp4' if os.path.exists('sample.mp4') else 'webcam',
                        help='Input source: video file, or "webcam" (default: sample.mp4 if present)')
    parser.add_argument('--webcam-id', type=int, default=0,
                        help='Webcam device ID (default: 0)')
    parser.add_argument('--classes', nargs='+', default=CLASS_NAMES,
                        help='List of classes to detect')
    parser.add_argument('--enable-sound', action='store_true', default=ENABLE_SOUND, help='Enable sound alerts on client')
    parser.add_argument('--sound-file', type=str, default=SOUND_FILE_PATH,
                        help='Path to MP3 alert sound file')
    parser.add_argument('--alert-cooldown', type=int, default=ALERT_COOLDOWN, help='Cooldown period between alerts in seconds')
    return parser.parse_args()

def draw_bounding_boxes(frame, results, class_names, filter_classes, violations):
    for violation_type in ['hardhat', 'mask', 'safety_vest']:
        for violation in violations[f'persons_without_{violation_type}']:
            x1, y1, x2, y2 = violation['bbox']
            label = f"No {violation_type.replace('safety_vest', 'Vest')} ID:{violation.get('id', 'N/A')}"
            color = (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            cls_id = int(box.cls)
            class_name = class_names[cls_id]
            if class_name not in filter_classes or class_name in ['NO-Hardhat', 'NO-Mask', 'NO-Safety Vest']:
                continue
            conf = float(box.conf)
            x1, y1, x2, y2 = [int(x) for x in box.xyxy[0]]
            track_id = int(box.id) if (hasattr(box, 'id') and box.id is not None) else 'N/A'
            label = f"{class_name} {conf:.2f} ID:{track_id}"
            color = (0, 255, 0) if class_name in ['Hardhat', 'Mask', 'Safety Vest'] else (255, 0, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame

app = FastAPI()
manager = ConnectionManager()
# Pre-populate latest_frame with an initial frame so browser gets instant 200 stream
_init_frame = np.zeros((360, 640, 3), dtype=np.uint8)
cv2.putText(_init_frame, "PPE Detection Stream Ready", (110, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (56, 189, 248), 2)
_, _init_buf = cv2.imencode('.jpg', _init_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
latest_frame = _init_buf.tobytes()
loop = None
capture_thread = None

args = parse_arguments()
os.makedirs('screenshots', exist_ok=True)
app.mount("/screenshots", StaticFiles(directory="screenshots"), name="screenshots")

model = YOLO('best.pt')
alert_system = PPEAlertSystem(
    enable_sound=args.enable_sound,
    alert_cooldown=args.alert_cooldown,
    sound_file_path=args.sound_file
)

filter_classes = [cls for cls in args.classes if cls in CLASS_NAMES]
if not filter_classes:
    filter_classes = CLASS_NAMES

if os.path.exists('sample.mp4'):
    source = 'sample.mp4'
elif args.source.lower() == 'webcam':
    source = args.webcam_id
else:
    source = args.source

print(f"Configured detection source: {source}", flush=True)

def capture_loop():
    global latest_frame
    
    # Always prioritize sample.mp4 on server
    active_source = 'sample.mp4' if os.path.exists('sample.mp4') else source
    print(f"Starting capture loop on: {active_source}", flush=True)
    
    cap = cv2.VideoCapture(active_source)
    if not cap.isOpened():
        print(f"Error: Could not open source {active_source}", flush=True)
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                # Loop video seamlessly
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret or frame is None:
                    cap.release()
                    time.sleep(0.1)
                    cap = cv2.VideoCapture(active_source)
                    time.sleep(0.1)
                    continue

            # Resize frame to 640px width to keep CPU usage low & prevent Render OOM (502)
            try:
                h, w = frame.shape[:2]
                if w > 640:
                    new_h = int(h * (640 / w))
                    frame = cv2.resize(frame, (640, new_h))
            except Exception:
                pass

            # Safe inference with tracker fallback
            try:
                try:
                    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
                except Exception:
                    results = model(frame, verbose=False)
                    
                violations = alert_system.check_ppe_violations(results, CLASS_NAMES)
                annotated_frame = draw_bounding_boxes(frame, results, CLASS_NAMES, filter_classes, violations)
                annotated_frame = alert_system.trigger_alert(annotated_frame, violations)
            except Exception as inf_err:
                annotated_frame = frame

            ret, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ret:
                latest_frame = buffer.tobytes()

            # Smooth 20 FPS stream
            time.sleep(0.045)
    except Exception as e:
        print(f"Error in capture_loop: {e}", flush=True)
    finally:
        cap.release()
        alert_system.cleanup()

def ensure_capture_started():
    global capture_thread
    if capture_thread is None or not capture_thread.is_alive():
        capture_thread = threading.Thread(target=capture_loop, daemon=True)
        capture_thread.start()

@app.on_event("startup")
def startup():
    global loop
    try:
        loop = asyncio.get_event_loop()
    except Exception:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

    def broadcast_alert(message):
        if loop and loop.is_running():
            asyncio.run_coroutine_threadsafe(manager.broadcast(message), loop)
    alert_system.alert_callback = broadcast_alert
    
    # Auto-start capture loop on server startup
    ensure_capture_started()

@app.get("/video")
async def video():
    ensure_capture_started()

    async def gen_frames():
        while True:
            if latest_frame is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')
                await asyncio.sleep(0.045)
            else:
                await asyncio.sleep(0.08)

    return StreamingResponse(gen_frames(), media_type='multipart/x-mixed-replace; boundary=frame')

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            if data == "start":
                ensure_capture_started()
    except WebSocketDisconnect:
        manager.disconnect(websocket)

@app.get("/export/csv")
async def export_csv():
    data = alert_system.violation_log
    df = pd.DataFrame(data)
    csv_content = df.to_csv(index=False)
    return Response(content=csv_content, media_type="text/csv", headers={"Content-Disposition": "attachment; filename=violation_report.csv"})

@app.get("/")
async def root():
    beep_script = ""
    audio_tag = ""
    play_command = ""
    if args.enable_sound:
        if args.sound_file:
            audio_tag = '<audio id="alert_sound" src="/alert_sound" preload="auto"></audio>'
            play_command = 'document.getElementById("alert_sound").play().catch(e => console.error("Error playing sound:", e));'
        else:
            beep_script = """
            function playBeep() {
                var audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                var oscillator = audioCtx.createOscillator();
                oscillator.type = 'sine';
                oscillator.frequency.setValueAtTime(800, audioCtx.currentTime);
                oscillator.connect(audioCtx.destination);
                oscillator.start();
                setTimeout(function() {
                    oscillator.stop();
                }, 500);
            }
            """
            play_command = 'playBeep();'

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>PPE Detection & Safety Compliance Dashboard</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/moment@2.29.4/moment.min.js"></script>
        <style>
            * {{ box-sizing: border-box; }}
            body {{
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
                margin: 0;
                padding: 0;
                background-color: #0f172a;
                color: #e2e8f0;
            }}
            .header {{
                background: linear-gradient(135deg, #1e3a8a, #0284c7);
                color: white;
                padding: 16px 24px;
                display: flex;
                align-items: center;
                justify-content: space-between;
                box-shadow: 0 4px 12px rgba(0,0,0,0.3);
            }}
            .header h1 {{
                margin: 0;
                font-size: 20px;
                font-weight: 700;
                letter-spacing: 0.5px;
            }}
            .badge-live {{
                background-color: #22c55e;
                color: #052e16;
                padding: 4px 12px;
                border-radius: 9999px;
                font-size: 12px;
                font-weight: 700;
                display: inline-flex;
                align-items: center;
                gap: 6px;
            }}
            .badge-live::before {{
                content: "";
                width: 8px;
                height: 8px;
                background-color: #14532d;
                border-radius: 50%;
                animation: pulse 1.5s infinite;
            }}
            @keyframes pulse {{
                0% {{ opacity: 1; transform: scale(1); }}
                50% {{ opacity: 0.4; transform: scale(1.3); }}
                100% {{ opacity: 1; transform: scale(1); }}
            }}
            .dashboard {{
                display: flex;
                flex-wrap: wrap;
                gap: 20px;
                padding: 20px;
                max-width: 1600px;
                margin: 0 auto;
            }}
            .main-panel {{
                flex: 1 1 650px;
                background-color: #1e293b;
                border-radius: 12px;
                padding: 20px;
                box-shadow: 0 4px 20px rgba(0,0,0,0.25);
                border: 1px solid #334155;
            }}
            .side-panel {{
                flex: 1 1 380px;
                background-color: #1e293b;
                border-radius: 12px;
                padding: 20px;
                box-shadow: 0 4px 20px rgba(0,0,0,0.25);
                border: 1px solid #334155;
                max-height: 88vh;
                overflow-y: auto;
            }}
            .controls-bar {{
                display: flex;
                align-items: center;
                gap: 12px;
                margin-bottom: 16px;
            }}
            button.btn-start {{
                background: linear-gradient(135deg, #10b981, #059669);
                color: white;
                border: none;
                padding: 10px 22px;
                cursor: pointer;
                font-size: 15px;
                font-weight: 600;
                border-radius: 8px;
                transition: all 0.2s;
                box-shadow: 0 2px 8px rgba(16, 185, 129, 0.3);
            }}
            button.btn-start:hover {{
                background: linear-gradient(135deg, #059669, #047857);
                transform: translateY(-1px);
            }}
            .video-container {{
                width: 100%;
                background-color: #0b0f19;
                border-radius: 10px;
                overflow: hidden;
                border: 2px solid #38bdf8;
                box-shadow: 0 4px 25px rgba(56, 189, 248, 0.15);
                min-height: 380px;
                display: flex;
                align-items: center;
                justify-content: center;
            }}
            img.video-feed {{
                width: 100%;
                height: auto;
                display: block;
                object-fit: contain;
            }}
            .stats-card {{
                background-color: #0f172a;
                border-radius: 8px;
                padding: 16px;
                margin-bottom: 20px;
                border: 1px solid #334155;
            }}
            .stats-card h3 {{
                margin: 0 0 12px 0;
                font-size: 16px;
                color: #38bdf8;
                border-bottom: 1px solid #334155;
                padding-bottom: 6px;
            }}
            .stats-grid {{
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 10px;
                margin-bottom: 14px;
            }}
            .stat-box {{
                background-color: #1e293b;
                padding: 10px 14px;
                border-radius: 6px;
                border-left: 4px solid #ef4444;
            }}
            .stat-box.safe {{
                border-left-color: #22c55e;
            }}
            .stat-label {{
                font-size: 12px;
                color: #94a3b8;
            }}
            .stat-value {{
                font-size: 20px;
                font-weight: 700;
                color: #f8fafc;
            }}
            .btn-download {{
                width: 100%;
                background: #0284c7;
                color: white;
                border: none;
                padding: 10px;
                font-size: 14px;
                font-weight: 600;
                border-radius: 6px;
                cursor: pointer;
                transition: background 0.2s;
            }}
            .btn-download:hover {{
                background: #0369a1;
            }}
            .chart-box {{
                background-color: #0f172a;
                border-radius: 8px;
                padding: 14px;
                margin-bottom: 20px;
                border: 1px solid #334155;
            }}
            .chart-box h4 {{
                margin: 0 0 10px 0;
                font-size: 14px;
                color: #94a3b8;
            }}
            .alert-item {{
                background-color: #0f172a;
                padding: 12px;
                margin-bottom: 10px;
                border-radius: 6px;
                border-left: 4px solid #ef4444;
                font-size: 13px;
                line-height: 1.4;
                white-space: pre-wrap;
            }}
            .alert-item img {{
                width: 100%;
                border-radius: 4px;
                margin-top: 8px;
            }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>PPE Detection & Safety Compliance System</h1>
            <div class="badge-live">LIVE MONITORING</div>
        </div>
        <div class="dashboard">
            <div class="main-panel">
                <div class="controls-bar">
                    <button id="start-btn" class="btn-start">▶ Start Detection Feed</button>
                    <span id="stream-status" style="font-size: 13px; color: #22c55e;">● Stream Active</span>
                </div>
                <div class="video-container">
                    <img id="video-feed" class="video-feed" src="/video" alt="PPE Detection Feed">
                </div>
            </div>
            <div class="side-panel">
                <div class="stats-card">
                    <h3>Violation Statistics</h3>
                    <div class="stats-grid">
                        <div class="stat-box">
                            <div class="stat-label">No Hardhat</div>
                            <div class="stat-value" id="hardhat-count">0</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-label">No Mask</div>
                            <div class="stat-value" id="mask-count">0</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-label">No Vest</div>
                            <div class="stat-value" id="vest-count">0</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-label">Total Violations</div>
                            <div class="stat-value" id="total-count">0</div>
                        </div>
                    </div>
                    <button id="download-btn" class="btn-download">Download CSV Report</button>
                </div>
                <div class="chart-box">
                    <h4>Unique Violations Summary</h4>
                    <canvas id="violation-chart" width="400" height="180"></canvas>
                </div>
                <div class="chart-box">
                    <h4>Hourly Violation Trends</h4>
                    <canvas id="timeline-chart" width="400" height="180"></canvas>
                </div>
                <div class="chart-box">
                    <h4>Recent Alert Logs</h4>
                    <div id="alert-list" style="max-height: 250px; overflow-y: auto;"></div>
                </div>
            </div>
        </div>
        {audio_tag}
        <script>
            {beep_script}
            const protocol = location.protocol === "https:" ? "wss://" : "ws://";
            const ws = new WebSocket(protocol + location.host + "/ws");

            function triggerStartFeed() {{
                if (ws.readyState === WebSocket.OPEN) {{
                    ws.send("start");
                }}
                const img = document.getElementById("video-feed");
                img.src = "/video?t=" + new Date().getTime();
                const btn = document.getElementById("start-btn");
                btn.innerText = "✔ Detection Running";
                btn.style.background = "#0284c7";
            }}

            ws.onopen = function() {{
                console.log("WebSocket connected!");
                triggerStartFeed();
            }};

            document.getElementById("start-btn").onclick = function() {{
                triggerStartFeed();
            }};

            const chartData = {{
                labels: ['No Hardhat', 'No Mask', 'No Safety Vest'],
                datasets: [{{
                    label: 'Unique Violations',
                    data: [0, 0, 0],
                    backgroundColor: ['rgba(239, 68, 68, 0.4)', 'rgba(56, 189, 248, 0.4)', 'rgba(234, 179, 8, 0.4)'],
                    borderColor: ['#ef4444', '#38bdf8', '#eab308'],
                    borderWidth: 2
                }}]
            }};

            const violationChart = new Chart(document.getElementById('violation-chart'), {{
                type: 'bar',
                data: chartData,
                options: {{
                    plugins: {{ legend: {{ display: false }} }},
                    scales: {{
                        y: {{ beginAtZero: true, grid: {{ color: '#334155' }}, ticks: {{ color: '#94a3b8' }} }},
                        x: {{ grid: {{ display: false }}, ticks: {{ color: '#94a3b8' }} }}
                    }}
                }}
            }});

            const timelineData = {{
                labels: [],
                datasets: [
                    {{ label: 'Hardhat', data: [], borderColor: '#ef4444', fill: false }},
                    {{ label: 'Mask', data: [], borderColor: '#38bdf8', fill: false }},
                    {{ label: 'Vest', data: [], borderColor: '#eab308', fill: false }}
                ]
            }};

            const timelineChart = new Chart(document.getElementById('timeline-chart'), {{
                type: 'line',
                data: timelineData,
                options: {{
                    scales: {{
                        y: {{ beginAtZero: true, grid: {{ color: '#334155' }}, ticks: {{ color: '#94a3b8' }} }},
                        x: {{ grid: {{ color: '#334155' }}, ticks: {{ color: '#94a3b8' }} }}
                    }}
                }}
            }});

            let logs = [];
            function updateTimeline() {{
                const buckets = {{}};
                logs.forEach(log => {{
                    const hour = moment(log.timestamp, "YYYY-MM-DD HH:mm:ss").format('YYYY-MM-DD HH:00');
                    if (!buckets[hour]) buckets[hour] = {{ hardhat: 0, mask: 0, safety_vest: 0 }};
                    buckets[hour][log.violation_type] += log.count;
                }});
                const sortedKeys = Object.keys(buckets).sort();
                timelineChart.data.labels = sortedKeys;
                timelineChart.data.datasets[0].data = sortedKeys.map(k => buckets[k].hardhat || 0);
                timelineChart.data.datasets[1].data = sortedKeys.map(k => buckets[k].mask || 0);
                timelineChart.data.datasets[2].data = sortedKeys.map(k => buckets[k].safety_vest || 0);
                timelineChart.update();
            }}

            ws.onmessage = function(event) {{
                const message = JSON.parse(event.data);
                if (message.type === "stats") {{
                    const data = message.stats;
                    document.getElementById("hardhat-count").textContent = data.hardhat;
                    document.getElementById("mask-count").textContent = data.mask;
                    document.getElementById("vest-count").textContent = data.safety_vest;
                    document.getElementById("total-count").textContent = data.total;
                    violationChart.data.datasets[0].data = [data.hardhat, data.mask, data.safety_vest];
                    violationChart.update();
                }} else if (message.type === "alert") {{
                    var alertList = document.getElementById("alert-list");
                    var alertDiv = document.createElement("div");
                    alertDiv.className = "alert-item";
                    alertDiv.textContent = message.log;
                    if (message.image) {{
                        var img = document.createElement("img");
                        img.src = message.image;
                        alertDiv.appendChild(img);
                    }}
                    alertList.prepend(alertDiv);
                    {play_command}
                }} else if (message.type === "violation") {{
                    logs.push(message.data);
                    updateTimeline();
                }}
            }};

            document.getElementById("download-btn").onclick = function() {{
                window.location.href = "/export/csv";
            }};
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

if args.sound_file:
    @app.get("/alert_sound")
    def get_alert_sound():
        return FileResponse(args.sound_file, media_type="audio/mpeg")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
