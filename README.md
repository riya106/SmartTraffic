# SmartTraffic AI 🚦
### Speed + Horn Violation Detector for Indian Roads

Built by **Riya Tyagi** | Research Project for Oxford MSc Application

---

## 🔗 Try It / See It

- **Live Demo:** [huggingface.co/spaces/RiyaTyagi/smarttraffic-ai-demo](https://huggingface.co/spaces/RiyaTyagi/smarttraffic-ai-demo)
- **Model + Code:** [huggingface.co/RiyaTyagi/smarttraffic-ai](https://huggingface.co/RiyaTyagi/smarttraffic-ai)

---

## 🎯 What This Does

Upload any traffic video → Get an AI-annotated output video showing:

| Feature | How | Status |
|---|---|---|
| 🚗 Vehicle Detection | Fine-tuned YOLOv8 (car, truck, bus, motorcycle, auto, tractor) | ✅ Active |
| 💨 Speed Estimation | Pixel displacement + FPS calibration | ✅ Active |
| 🔊 Horn Detection | Librosa spectral analysis (800–3500 Hz range) | ✅ Active |
| 📢 Noise Level (dB) | RMS energy per audio window | ✅ Active |
| 🚨 Violation Alerts | Real-time on-screen banner + stats | ✅ Active |
| ⛑️ Helmet Detection | Dedicated model being retrained for accuracy | 🚧 In development |

**Note:** Helmet detection is temporarily disabled while the dedicated helmet-classification model is retrained. Early testing surfaced accuracy issues (incorrect crop region and a class-matching bug), so it's been removed until it meets a reliable accuracy bar — rather than shipping a feature that gives wrong results.

---

## ⚖️ Indian Law Context (Motor Vehicles Act, 1988)

- **Section 194F**: Honking in silence zones → ₹1,000 (1st offence), ₹2,000 (repeat)
- **Pressure horns in Delhi**: Fine up to ₹12,000
- **Night honking** (10 PM – 6 AM): Minimum ₹1,000 fine
- **Silence zones**: Within 100m of hospitals, courts, schools (40–50 dB limit)
- **Problem**: Only 0.22% of traffic challans issued for horn violations → This AI system automates enforcement!

---

## 📁 Project Structure

```
smarttraffic/
├── app.py               # Flask backend — detection pipeline
├── templates/
│   └── index.html       # Frontend UI
├── best.pt              # Fine-tuned YOLOv8 model (Indian vehicle classes)
├── yolov8n.pt            # Base YOLOv8 model (required alongside best.pt)
├── requirements.txt      # Python dependencies
├── Dockerfile            # For deployment (Hugging Face Spaces)
├── uploads/              # Temp uploaded videos (created at runtime)
└── outputs/              # Processed output videos (created at runtime)
```

---

## 🚀 Setup & Run Locally

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Also make sure **ffmpeg** is installed:
```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows — download from https://ffmpeg.org/download.html
```

### 2. Place both model files

Make sure both `best.pt` and `yolov8n.pt` are in the project root — `app.py` uses both together (the fine-tuned model for Indian vehicle classes, and the base model for stable tracking).

### 3. Start the server

```bash
python app.py
```

### 4. Open in browser

```
http://localhost:7860
```

---

## 🔬 How Horn Detection Works

```
Video Input
    │
    ├── Video frames ──→ YOLOv8 (best.pt + yolov8n.pt merged) ──→ Vehicle tracking + Speed estimation
    │
    └── Audio track ──→ ffmpeg extract ──→ Librosa analysis
                                                │
                                    ┌───────────┴───────────┐
                                    │  Acoustic analysis     │
                                    │  • RMS energy (loud?)  │
                                    │  • Centroid 800–3500Hz │
                                    │  • Low ZCR (pure tone) │
                                    └───────────┬───────────┘
                                                │
                                    Horn event detected?
                                        YES → Mark timestamp
                                        NO  → Skip

Combine: Horn timestamp → closest vehicles in frame → VIOLATION ALERT
```

**Note on accuracy:** Horn detection uses acoustic heuristics (fixed thresholds for loudness, frequency range, and tone purity) rather than a trained classifier, and dB values are relative estimates rather than calibrated SPL measurements. It performs well on typical horn sounds but may occasionally misclassify other loud tonal noises.

---

## 📊 Output Stats

The system generates a full report including:
- Total vehicles detected
- Average & maximum speed (km/h)
- Number of horn/noise events
- Average noise level (dB)
- Horn event timeline with timestamps

---

## 🧪 Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, Flask |
| AI Detection | Ultralytics YOLOv8 (fine-tuned + base model) |
| Video Processing | OpenCV |
| Audio Analysis | Librosa, SoundFile |
| Audio Extraction | FFmpeg |
| Frontend | HTML, CSS, Vanilla JS |
| Deployment | Docker, Hugging Face Spaces |

---

## 📄 Research Paper

This project is the basis for a research paper in progress:

**"Smart Traffic Violation Detection for Indian Urban Roads: Real-Time Vehicle Speed Estimation and Horn Noise Classification Using YOLOv8"**

Target publication: **IEEE Conference on Intelligent Transportation Systems (ITSC)**

---

## 🎓 Academic Context

- **Author**: Riya Tyagi, B.Tech CSE (AI & ML), Galgotias College of Engineering
- **Purpose**: Research paper + Oxford MSc Application portfolio
- **Problem addressed**: Delhi noise pollution (90 dB peak vs WHO limit 55 dB)
- **Real-world impact**: Automates enforcement of Section 194F, Motor Vehicles Act 1988

---

## 🛣️ Roadmap

- ✅ Vehicle detection, speed estimation, horn/noise detection — live
- 🚧 Dedicated helmet-compliance model — retraining for accuracy
- 🚧 Expanding dataset across more Indian cities
- 📋 Formal research paper — targeting arXiv + IEEE ITSC

---

## ⚖️ License

Released under **CC BY-NC 4.0** — free for research and non-commercial use. For commercial licensing inquiries, please reach out via GitHub or Hugging Face.

---

*"Laws exist. Enforcement doesn't. AI bridges the gap."*
