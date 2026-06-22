# Smart AI Object Detector with Voice Alerts 👁️🤖🎙️

A real-time, high-accuracy object detection web application built using **Python**, **Streamlit**, and **YOLOv8 (Small)**. Optimized specifically for Linux environments (like Pop!_OS/Ubuntu), this app filters specific target objects and announces their presence out loud using a multi-threaded system audio engine.

## 🚀 Features

- **Real-Time Detection:** Smooth webcam video streaming using OpenCV with V4L2 optimization.
- **Upgraded Accuracy:** Powered by `yolov8s.pt` (Small) to drastically minimize false positives and wrong classifications.
- **Smart Filtering (Whitelist):** Specifically tracks and identifies only high-priority objects: **Humans**, **Phones**, and **Bottles**.
- **Multi-Threaded Voice Announcements:** Background voice threads announce `"{Object} detected"` instantly without causing lag or freezing the live video stream.
- **Interactive UI:** Dynamic slider to adjust the AI's confidence threshold on the fly.

## 🛠️ Installation & Setup

Follow these steps to run the project locally on your system:
