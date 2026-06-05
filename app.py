import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
import cvzone
from PIL import Image
import tempfile
import os

# -----------------------------
# Streamlit Config
# -----------------------------
st.set_page_config(page_title="Real-Time Crowd Counting System", layout="wide")

st.title("📹 Real-Time Crowd Counting System")
st.write("Upload a video and detect/count people in real-time using YOLOv8.")

# -----------------------------
# Load YOLO Model
# -----------------------------
@st.cache_resource
def load_model():
    try:
        st.info("📥 Loading YOLO model... This may take a moment on first run.")
        model = YOLO("yolov8n.pt")   # lightweight model
        st.success("✅ Model loaded successfully!")
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None

try:
    model = load_model()
    if model is None:
        st.stop()
except Exception as e:
    st.error(f"Failed to load YOLO model: {str(e)}")
    st.stop()

# COCO class for person = 0
PERSON_CLASS_ID = 0

# -----------------------------
# Sidebar Settings
# -----------------------------
st.sidebar.header("Settings")

confidence = st.sidebar.slider(
    "Detection Confidence",
    min_value=0.1,
    max_value=1.0,
    value=0.4,
    step=0.05
)

show_boxes = st.sidebar.checkbox("Show Bounding Boxes", value=True)

# -----------------------------
# Upload Video
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload Video",
    type=["mp4", "avi", "mov"]
)

# -----------------------------
# Main Processing
# -----------------------------
if uploaded_file is not None:
    try:
        st.info("📹 Processing video... Please wait.")
        
        # Save uploaded video temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_file:
            temp_file.write(uploaded_file.read())
            temp_path = temp_file.name

        cap = cv2.VideoCapture(temp_path)
        
        if not cap.isOpened():
            st.error("❌ Failed to open video file.")
        else:
            stframe = st.empty()
            count_display = st.empty()
            frame_count = 0

            while cap.isOpened():
                success, frame = cap.read()

                if not success:
                    st.success("✅ Video processing complete!")
                    break

                frame_count += 1
                
                # Resize frame
                frame = cv2.resize(frame, (900, 500))

                # YOLO Detection
                try:
                    results = model(frame, verbose=False)
                    person_count = 0

                    for result in results:
                        boxes = result.boxes

                        for box in boxes:
                            cls = int(box.cls[0])
                            conf = float(box.conf[0])

                            if cls == PERSON_CLASS_ID and conf > confidence:
                                person_count += 1

                                if show_boxes:
                                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                                    cv2.rectangle(
                                        frame,
                                        (x1, y1),
                                        (x2, y2),
                                        (0, 255, 0),
                                        2
                                    )

                                    label = f"Person {conf:.2f}"

                                    cvzone.putTextRect(
                                        frame,
                                        label,
                                        (x1, y1 - 10),
                                        scale=1,
                                        thickness=1
                                    )

                    # Display Crowd Count
                    cv2.rectangle(frame, (20, 20), (300, 80), (0, 0, 0), -1)

                    cv2.putText(
                        frame,
                        f"People Count: {person_count}",
                        (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 255),
                        2
                    )

                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    # Display video
                    stframe.image(frame_rgb, channels="RGB")

                    # Display count separately
                    count_display.metric("Current Crowd Count", person_count)
                    
                except Exception as e:
                    st.error(f"Error processing frame {frame_count}: {str(e)}")
                    break

            cap.release()
            
            # Clean up temp file
            try:
                os.unlink(temp_path)
            except:
                pass
                
    except Exception as e:
        st.error(f"❌ Error processing video: {str(e)}")
        import traceback
        st.error(traceback.format_exc())

else:
    st.info("👆 Please upload a video file to get started.")