import os
import uuid
import threading
import subprocess
import numpy as np
from flask import Flask, request, jsonify, send_file, render_template

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
OUTPUT_FOLDER = os.path.join(BASE_DIR, 'outputs')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    'mp4', 'avi', 'mov', 'mkv', 'webm',
    'flv', 'wmv', 'm4v', '3gp', 'ts', 'mpeg', 'mpg', 'ogv', 'mts', 'm2ts'
}

# ── Confidence thresholds ─────────────────────────────────────────────────────
STOCK_CONF     = 0.25   # Stock YOLOv8n — large diverse training, high confidence ok
FINETUNED_CONF = 0.10   # SmartTraffic-YOLO — smaller dataset, lower threshold needed

# ── Vehicle size categories for color coding ──────────────────────────────────
SMALL_LABELS  = {'motorcycle', 'two wheeler', 'two-wheeler', 'bike'}
MEDIUM_LABELS = {'car', 'vikram', 'three wheeler', 'three-wheeler', 'modified', 'auto'}
LARGE_LABELS  = {'bus', 'truck', 'tractor', 'fixed obstacle'}

COLOR_SMALL   = (255, 220, 0)    # Yellow  — bikes
COLOR_MEDIUM  = (0,   210, 100)  # Green   — cars/autos
COLOR_LARGE   = (0,   140, 255)  # Orange  — buses/trucks
COLOR_NOISE   = (0,   0,   255)  # Red     — noise culprit RIGHT NOW
COLOR_TOPOFF  = (0,   80,  255)  # Deep orange — top cumulative noise offender
COLOR_DEFAULT = (180, 180, 180)  # Grey    — fallback

# ── Clean single-word display labels ─────────────────────────────────────────
DISPLAY_LABEL = {
    'car':            'Car',
    'bus':            'Bus',
    'truck':          'Truck',
    'motorcycle':     'Bike',
    'two wheeler':    'Bike',
    'two-wheeler':    'Bike',
    'three wheeler':  'Auto',
    'three-wheeler':  'Auto',
    'vikram':         'Vikram',
    'tractor':        'Tractor',
    'modified':       'Modified',
    'fixed obstacle': 'Obstacle',
    'person':         'Person',
}

jobs = {}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_vehicle_color(label_lower):
    if label_lower in SMALL_LABELS:  return COLOR_SMALL
    if label_lower in MEDIUM_LABELS: return COLOR_MEDIUM
    if label_lower in LARGE_LABELS:  return COLOR_LARGE
    return COLOR_DEFAULT


def short_label(label):
    return DISPLAY_LABEL.get(label.lower(), label.split()[0].capitalize())


# ─────────────────────────────────────────────────────────────────────────────
#  AUDIO ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
def extract_audio_analysis(video_path, video_fps=30):
    try:
        import librosa
        base, _ = os.path.splitext(video_path)
        audio_path = base + '_audio.wav'
        subprocess.run(
            ['ffmpeg', '-y', '-i', video_path,
             '-vn', '-acodec', 'pcm_s16le', '-ar', '22050', '-ac', '1', audio_path],
            capture_output=True, timeout=120
        )
        if not os.path.exists(audio_path) or os.path.getsize(audio_path) < 1000:
            return [], {}, []

        y, sr = librosa.load(audio_path, sr=22050, mono=True)

        samples_per_frame = max(1, int(sr / video_fps))
        frame_db = {}
        for fi in range(len(y) // samples_per_frame):
            chunk = y[fi * samples_per_frame:(fi + 1) * samples_per_frame]
            rms   = float(np.sqrt(np.mean(chunk ** 2)))
            frame_db[fi] = round(20 * np.log10(rms + 1e-9) + 90, 1)

        window_size = int(sr * 0.5)
        hop_size    = int(sr * 0.25)
        horn_events, noise_levels = [], []

        for start in range(0, len(y) - window_size, hop_size):
            chunk     = y[start:start + window_size]
            timestamp = start / sr
            rms       = float(np.sqrt(np.mean(chunk ** 2)))
            centroid  = float(librosa.feature.spectral_centroid(y=chunk, sr=sr).mean())
            zcr       = float(librosa.feature.zero_crossing_rate(chunk).mean())
            db        = round(20 * np.log10(rms + 1e-9) + 90, 1)
            noise_levels.append({'timestamp': round(timestamp, 2), 'db': db})
            if rms > 0.04 and 800 < centroid < 3500 and zcr < 0.15:
                horn_events.append({
                    'timestamp':  round(timestamp, 2),
                    'db':         db,
                    'confidence': round(min(rms * 15, 1.0), 2)
                })

        if os.path.exists(audio_path):
            os.remove(audio_path)

        merged = []
        for ev in horn_events:
            if merged and ev['timestamp'] - merged[-1]['timestamp'] < 1.0:
                merged[-1]['db'] = max(merged[-1]['db'], ev['db'])
            else:
                merged.append(ev)
        return merged, frame_db, noise_levels

    except Exception as e:
        print(f"Audio error: {e}")
        return [], {}, []


# ─────────────────────────────────────────────────────────────────────────────
#  NOISE CULPRIT
# ─────────────────────────────────────────────────────────────────────────────
def find_noise_culprit(boxes, ids, db_level, frame_width,
                       vehicle_noise_score, vehicle_noise_events):
    if db_level < 75 or len(boxes) == 0:
        return None
    weight    = (db_level - 75) / 10.0
    best_id   = None
    best_area = -1
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        area  = (x2 - x1) * (y2 - y1)
        cx    = (x1 + x2) / 2
        bonus = 1.0 - abs(cx - frame_width / 2) / (frame_width / 2) * 0.3
        wa    = area * bonus
        if wa > best_area:
            best_area = wa
            best_id   = int(ids[i])
    if best_id is not None:
        vehicle_noise_score[best_id]  = vehicle_noise_score.get(best_id, 0.0) + weight
        vehicle_noise_events[best_id] = vehicle_noise_events.get(best_id, 0) + 1
    return best_id


# ─────────────────────────────────────────────────────────────────────────────
#  IoU DEDUPLICATION — prevents double boxes on same vehicle
# ─────────────────────────────────────────────────────────────────────────────
def iou(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter  = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0: return 0.0
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def merge_detections(s_boxes, s_ids, s_cls, s_names,
                     ft_boxes, ft_ids, ft_cls, ft_names):
    m_boxes  = list(s_boxes)
    m_ids    = list(s_ids)
    m_labels = [s_names.get(int(c), 'Vehicle') for c in s_cls]
    ID_OFFSET = 10000
    for i, fbox in enumerate(ft_boxes):
        if not any(iou(fbox, sb) > 0.45 for sb in s_boxes):
            m_boxes.append(fbox)
            m_ids.append(int(ft_ids[i]) + ID_OFFSET)
            m_labels.append(ft_names.get(int(ft_cls[i]), 'Vehicle'))
    return m_boxes, m_ids, m_labels



# ─────────────────────────────────────────────────────────────────────────────
#  COMPACT RIGHT SIDEBAR HUD
# ─────────────────────────────────────────────────────────────────────────────
def draw_sidebar(frame, height, width, stats):
    import cv2
    PANEL_W = 185
    PAD     = 7
    LINE_H  = 20
    FONT    = cv2.FONT_HERSHEY_SIMPLEX
    FS      = 0.44
    FT      = 1

    lines   = list(stats.items())
    panel_h = len(lines) * LINE_H + PAD * 2
    x0, y0  = width - PANEL_W - 5, 5
    x1, y1  = width - 5, y0 + panel_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (55, 55, 55), 1)

    for idx, (label, (value, colour)) in enumerate(lines):
        yt  = y0 + PAD + idx * LINE_H + LINE_H - 3
        val = str(value)
        cv2.putText(frame, label, (x0 + PAD, yt), FONT, FS, (150, 150, 150), FT)
        cv2.putText(frame, val,
                    (x1 - PAD - len(val) * 7, yt),
                    FONT, FS, colour, FT)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN PROCESSING THREAD
# ─────────────────────────────────────────────────────────────────────────────
def process_video(job_id, input_path, output_path):
    try:
        from ultralytics import YOLO
        import cv2

        jobs[job_id]['status']  = 'processing'
        jobs[job_id]['message'] = 'Loading AI models...'

        # ── Load models (helmet detection temporarily disabled) ───────────────
        stock_path   = os.path.join(BASE_DIR, 'yolov8n.pt')
        ft_path      = os.path.join(BASE_DIR, 'best.pt')

        stock_model  = YOLO(stock_path)
        ft_model     = YOLO(ft_path)      if os.path.exists(ft_path)     else None

        stock_names  = stock_model.names
        ft_names     = ft_model.names    if ft_model     else {}

        ft_name_to_id = {v.lower(): k for k, v in ft_names.items()}
        ft_classes    = [ft_name_to_id[l] for l in
                         ['car', 'bus', 'truck', 'two wheeler',
                          'three wheeler', 'vikram', 'tractor']
                         if l in ft_name_to_id]

        using_ft     = ft_model     is not None
        model_tag    = 'ST-YOLO' if using_ft else 'YOLOv8n'

        # ── Transcode ─────────────────────────────────────────────────────────
        jobs[job_id]['message'] = 'Transcoding video...'
        base, _ = os.path.splitext(input_path)
        tc_path = base + '_tc.mp4'
        subprocess.run(
            ['ffmpeg', '-y', '-i', input_path,
             '-c:v', 'libx264', '-preset', 'fast', '-crf', '22', '-an', tc_path],
            capture_output=True, timeout=300
        )
        read_path = tc_path if (os.path.exists(tc_path) and
                                os.path.getsize(tc_path) > 1000) else input_path

        cap_p        = cv2.VideoCapture(read_path)
        fps          = cap_p.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap_p.get(cv2.CAP_PROP_FRAME_COUNT))
        width        = int(cap_p.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap_p.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap_p.release()

        # ── Audio ─────────────────────────────────────────────────────────────
        jobs[job_id]['message'] = 'Analysing audio for horn events...'
        horn_events, frame_db, noise_levels = extract_audio_analysis(input_path, fps)
        horn_ts = set(int(ev['timestamp']) for ev in horn_events)

        cap = cv2.VideoCapture(read_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open: {read_path}")

        tmp_out = output_path.replace('.mp4', '_raw.mp4')
        out     = cv2.VideoWriter(tmp_out, cv2.VideoWriter_fourcc(*'mp4v'),
                                  fps, (width, height))

        prev_pos        = {}
        speed_dict      = {}
        max_speeds      = {}
        frame_count     = 0
        total_vehicles  = set()
        v_noise_score   = {}
        v_noise_events  = {}

        jobs[job_id]['message'] = 'Detecting vehicles and noise...'

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            cur_sec      = int(frame_count / fps)
            horn_active  = cur_sec in horn_ts
            db_now       = frame_db.get(frame_count - 1, 0.0)
            jobs[job_id]['progress'] = min(
                int(frame_count / max(total_frames, 1) * 100), 99)

            # ── Model 1: Stock YOLOv8n ────────────────────────────────────────
            sr      = stock_model.track(frame, persist=True, verbose=False,
                                        classes=[2, 3, 5, 7], conf=STOCK_CONF)
            s_boxes = sr[0].boxes.xyxy.cpu().numpy() if sr[0].boxes.id is not None else []
            s_ids   = sr[0].boxes.id.cpu().numpy()   if sr[0].boxes.id is not None else []
            s_cls   = sr[0].boxes.cls.cpu().numpy()  if sr[0].boxes.id is not None else []

            # ── Model 2: SmartTraffic-YOLO ────────────────────────────────────
            ft_boxes, ft_ids, ft_cls_arr = [], [], []
            if ft_model and ft_classes:
                fr = ft_model.predict(frame, verbose=False,
                                      classes=ft_classes, conf=FINETUNED_CONF)
                if fr[0].boxes is not None and len(fr[0].boxes) > 0:
                    ft_boxes   = fr[0].boxes.xyxy.cpu().numpy()
                    ft_ids     = list(range(len(ft_boxes)))
                    ft_cls_arr = fr[0].boxes.cls.cpu().numpy()

            # ── Merge + deduplicate ───────────────────────────────────────────
            m_boxes, m_ids, m_labels = merge_detections(
                s_boxes, s_ids, s_cls, stock_names,
                ft_boxes, ft_ids, ft_cls_arr, ft_names
            )

            # ── Noise culprit ─────────────────────────────────────────────────
            culprit_id = find_noise_culprit(
                m_boxes, m_ids, db_now, width,
                v_noise_score, v_noise_events
            )
            top_id = (max(v_noise_score, key=v_noise_score.get)
                      if v_noise_score else None)

            # ── Draw each vehicle ─────────────────────────────────────────────
            for i, box in enumerate(m_boxes):
                x1, y1, x2, y2 = map(int, box)
                cx  = (x1 + x2) // 2
                cy  = (y1 + y2) // 2
                oid = int(m_ids[i])
                lbl = m_labels[i]
                lbl_l = lbl.lower()
                total_vehicles.add(oid)

                # Speed
                if oid in prev_pos:
                    px, py = prev_pos[oid]
                    dist   = np.sqrt((cx - px) ** 2 + (cy - py) ** 2)
                    spd    = int(dist * 0.05 * fps * 3.6)
                    speed_dict[oid] = spd
                    max_speeds[oid] = max(max_speeds.get(oid, 0), spd)
                prev_pos[oid] = (cx, cy)

                spd        = speed_dict.get(oid, 0)
                is_culprit = (oid == culprit_id)
                is_top     = (oid == top_id and v_noise_events.get(oid, 0) >= 3)

                # Color — noise overrides size-based
                if is_culprit:   color = COLOR_NOISE
                elif is_top:     color = COLOR_TOPOFF
                else:            color = get_vehicle_color(lbl_l)

                # Thin bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

                # Clean label tag above box
                disp = short_label(lbl)
                if is_culprit:  disp = f"HORN {db_now:.0f}dB"
                elif is_top:    disp = f"TOP#{oid}"

                (tw, th), _ = cv2.getTextSize(
                    disp, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                cv2.rectangle(frame,
                              (x1, y1 - th - 6), (x1 + tw + 4, y1),
                              color, -1)
                cv2.putText(frame, disp, (x1 + 2, y1 - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)

                # Speed badge below box
                if spd > 2:
                    spd_txt = f"{spd}km/h"
                    (sw, sh), _ = cv2.getTextSize(
                        spd_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
                    cv2.rectangle(frame,
                                  (x1, y2), (x1 + sw + 4, y2 + sh + 4),
                                  (20, 20, 20), -1)
                    cv2.putText(frame, spd_txt, (x1 + 2, y2 + sh + 1),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

            # ── Slim noise banner at bottom ───────────────────────────────────
            if culprit_id is not None:
                ov = frame.copy()
                cv2.rectangle(ov, (0, height - 32), (width, height),
                              (0, 0, 160), -1)
                cv2.addWeighted(ov, 0.7, frame, 0.3, 0, frame)
                cv2.putText(frame,
                            f"NOISE: Vehicle #{culprit_id}  {db_now:.0f} dB",
                            (10, height - 9),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            elif horn_active:
                ov = frame.copy()
                cv2.rectangle(ov, (0, height - 28), (width, height),
                              (0, 0, 120), -1)
                cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)
                cv2.putText(frame, "Horn detected - localising...",
                            (10, height - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 255), 1)

            # ── Right sidebar HUD ─────────────────────────────────────────────
            top_id = (max(v_noise_score, key=v_noise_score.get)
                      if v_noise_score else None)

            sidebar = {
                'Model':    (model_tag,              (180, 180, 255)),
                'Vehicles': (len(total_vehicles),     (255, 255, 255)),
                'Horn':     (len(horn_events),         (0,   200, 255)),
                'dB Now':   (f"{db_now:.0f}",          (0,   200, 255)),
            }
            if top_id is not None:
                sidebar['TopNoise'] = (
                    f"#{top_id}({v_noise_events.get(top_id, 0)}x)",
                    (0, 80, 255)
                )

            draw_sidebar(frame, height, width, sidebar)
            out.write(frame)

        cap.release()
        out.release()

        # ── Re-encode HD ──────────────────────────────────────────────────────
        jobs[job_id]['message'] = 'Encoding HD video...'
        subprocess.run([
            'ffmpeg', '-y', '-i', tmp_out,
            '-c:v', 'libx264', '-preset', 'slow', '-crf', '18',
            '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
            '-pix_fmt', 'yuv420p', output_path
        ], capture_output=True, timeout=600)

        for p in [tmp_out, tc_path]:
            if os.path.exists(p): os.remove(p)

        speeds    = list(speed_dict.values())
        avg_speed = int(sum(speeds) / len(speeds)) if speeds else 0
        max_speed = max(max_speeds.values())        if max_speeds else 0
        avg_db    = (round(sum(n['db'] for n in noise_levels) / len(noise_levels), 1)
                     if noise_levels else 0)
        noise_ranking = sorted(
            [{'vehicle_id': vid, 'noise_score': round(sc, 2),
              'noise_events': v_noise_events.get(vid, 0)}
             for vid, sc in v_noise_score.items()],
            key=lambda x: x['noise_score'], reverse=True
        )

        jobs[job_id].update({
            'status':      'done',
            'progress':    100,
            'message':     'Done!',
            'output_file': os.path.basename(output_path),
            'stats': {
                'model_used':      model_tag,
                'total_vehicles':  len(total_vehicles),
                'avg_speed':       avg_speed,
                'max_speed':       max_speed,
                'horn_violations': len(horn_events),
                'avg_noise_db':    avg_db,
                'total_frames':    frame_count,
                'horn_timeline':   horn_events[:20],
                'noise_ranking':   noise_ranking[:10],
            }
        })

    except Exception as e:
        import traceback
        jobs[job_id]['status']  = 'error'
        jobs[job_id]['message'] = traceback.format_exc()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    if 'video' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    file = request.files['video']
    if not file or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    job_id      = str(uuid.uuid4())[:8]
    ext         = file.filename.rsplit('.', 1)[-1].lower()
    input_path  = os.path.join(app.config['UPLOAD_FOLDER'], f"{job_id}.{ext}")
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], f"out_{job_id}.mp4")
    file.save(input_path)

    jobs[job_id] = {'status': 'queued', 'progress': 0,
                    'message': 'Queued...', 'output_file': None, 'stats': None}
    t = threading.Thread(target=process_video,
                         args=(job_id, input_path, output_path))
    t.daemon = True
    t.start()
    return jsonify({'job_id': job_id})


@app.route('/status/<job_id>')
def status(job_id):
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404
    return jsonify(jobs[job_id])


@app.route('/download/<filename>')
def download(filename):
    path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if not os.path.exists(path):
        return jsonify({'error': 'File not found'}), 404
    return send_file(path, as_attachment=True,
                     download_name='smart_traffic_analysis.mp4')


if __name__ == '__main__':
    app.run(debug=True, port=5000)