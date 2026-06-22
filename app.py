import streamlit as st
import cv2
from ultralytics import YOLO
import time
import os  # To access Linux audio system
import threading  # To speak in the background without freezing the video stream

# 1. Page Configuration & UI Setup
st.set_page_config(page_title="Smart AI Object Detector", layout="centered")
st.title("Smart AI Object Detection App 👁️🤖🎙️")
st.write("Upgraded Version: Using high-accuracy YOLOv8s to prevent false detections.")

# 2. Load Smarter YOLOv8 Model (Upgraded from Nano to Small for better accuracy)
@st.cache_resource  
def load_model():
    # This will automatically download a ~22MB sharper model on the first run
    return YOLO("yolov8s.pt") 

model = load_model()

# 3. Sidebar Control (Kept at 0.55 default to eliminate weak/false predictions)
conf_threshold = st.sidebar.slider("AI Confidence Threshold", 0.0, 1.0, 0.55, 0.05)
st.sidebar.write("Higher threshold means the AI only speaks when it is absolutely sure.")

# 4. Webcam Controls
run_app = st.checkbox("Turn On Webcam")
FRAME_WINDOW = st.image([]) 

# Linux Speech Worker Function (Uses native system engine to prevent crashes)
def speak_text(text):
    os.system(f"spd-say '{text}'")

# Cooldown tracking variables to prevent spamming audio
if 'last_spoken_time' not in st.session_state:
    st.session_state.last_spoken_time = 0
spoken_cooldown = 3.5  # Time gap in seconds between voice announcements

# 5. OBJECT FILTER SYSTEM (Whitelisting & Custom Names)
ALLOWED_OBJECTS = {
    "person": "human",
    "cell phone": "phone",
    "bottle": "bottle"
}

# 6. Core Video Processing Loop
if run_app:
    # Direct device path and V4L2 backend forced for optimal Pop!_OS performance
    camera = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Flush old/corrupted buffer frames out of the camera memory
    for _ in range(5):
        camera.read()
        
    while run_app:
        success, frame = camera.read()
        if not success:
            st.error("Webcam stream blocked or device is busy. Try restarting the app.")
            break
            
        # Convert OpenCV BGR frame to standard RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Run AI inference with our confidence threshold
        results = model(frame_rgb, conf=conf_threshold, verbose=False)
        
        # Render bounding boxes onto the frame
        annotated_frame = results[0].plot()
        FRAME_WINDOW.image(annotated_frame, channels="RGB")
        
        # 🎙️ Filtered Speech Announcement Logic
        current_time = time.time()
        
        if len(results[0].boxes) > 0 and (current_time - st.session_state.last_spoken_time > spoken_cooldown):
            # Extract the label of the highest-confidence object detected
            box = results[0].boxes[0]
            class_id = int(box.cls[0])
            yolo_object_name = model.names[class_id]
            
            # Check if the detected object is in our whitelisted dictionary
            if yolo_object_name in ALLOWED_OBJECTS:
                custom_name = ALLOWED_OBJECTS[yolo_object_name]
                text_to_speak = f"{custom_name} detected"
                
                # Start speech in a background thread to prevent loop stuttering
                voice_thread = threading.Thread(target=speak_text, args=(text_to_speak,))
                voice_thread.start()
                
                st.session_state.last_spoken_time = current_time
        
        time.sleep(0.01)
        
    camera.release()
else:
    st.info("Check the 'Turn On Webcam' box above to start the application.")