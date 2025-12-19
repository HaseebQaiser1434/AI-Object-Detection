
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import tempfile
import matplotlib.pyplot as plt
import base64

# -------------------- Page Config --------------------
st.set_page_config(
    page_title="AI Object Detection",
    page_icon="🤖",
    layout="wide"
)

# -------------------- Load Background Image --------------------
def load_bg_image():
    try:
        with open("istockphoto-2200550660-612x612.jpg", "rb") as f:
            return base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        return ""

bg_img = load_bg_image()

# -------------------- CSS Styling --------------------
bg_css = f"""
<style>
/* MAIN BACKGROUND */
[data-testid="stAppViewContainer"] {{
    background:
        linear-gradient(rgba(0,0,0,0.55), rgba(0,0,0,0.55)),
        url("data:image/jpg;base64,{bg_img}");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
}}

/* GLASS CARD (BLACK BLUR) */
.glass {{
    background: rgba(0, 0, 0, 0.55);
    backdrop-filter: blur(2px);
    -webkit-backdrop-filter: blur(2px);
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.35);
    color: white;
}}

/* HEADINGS */
.glass h1, .glass h3, .glass p {{
    color: white;
}}

/* SLIDE ANIMATIONS */
@keyframes slideDown {{
  from {{opacity:0; transform: translateY(-30px);}}
  to {{opacity:1; transform: translateY(0);}}
}}
@keyframes slideUp {{
  from {{opacity:0; transform: translateY(30px);}}
  to {{opacity:1; transform: translateY(0);}}
}}
@keyframes slideLeft {{
  from {{opacity:0; transform: translateX(-30px);}}
  to {{opacity:1; transform: translateX(0);}}
}}
@keyframes slideRight {{
  from {{opacity:0; transform: translateX(30px);}}
  to {{opacity:1; transform: translateX(0);}}
}}

.slide-down {{animation: slideDown 1s ease;}}
.slide-up {{animation: slideUp 1s ease;}}
.slide-left {{animation: slideLeft 1s ease;}}
.slide-right {{animation: slideRight 1s ease;}}

/* BUTTON */
.stButton>button {{
    background-color: #00c853;
    color: white;
    border-radius: 10px;
    font-size: 17px;
    padding: 10px 20px;
    width: 100%;
}}

/* CREDIT */
.credit {{
    position: fixed;
    bottom: 15px;
    right: 20px;
    font-size: 14px;
}}
</style>
"""

st.markdown(bg_css, unsafe_allow_html=True)

# -------------------- TITLE --------------------
st.markdown("""
<div class="glass slide-down" style="text-align:center; margin-bottom:25px;">
  <h1>🤖 AI Object Detection</h1>
  <p>Upload an image and detect objects instantly using deep learning</p>
</div>
""", unsafe_allow_html=True)

# -------------------- LOAD MODEL --------------------
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# -------------------- UPLOAD SECTION --------------------
st.markdown("""
<div class="glass slide-left" style="margin-bottom:15px;">
<h3>📤 Upload Image</h3>
</div>
""", unsafe_allow_html=True)

uploaded_image = st.file_uploader(
    "Drag & drop or browse an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_image:
    image = Image.open(uploaded_image)

    col1, col2, col3 = st.columns([3,3,2])
    with col1:
        st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("✨ Detect Objects"):
        with st.spinner("AI is working..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                image.save(tmp.name)
                results = model.predict(tmp.name, conf=0.25)

            result_img = results[0].plot()
            result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

        with col2:
            st.image(result_img, caption="Detection Result", use_column_width=True)

        with col3:
            class_counts = {}
            for r in results:
                if r.boxes is not None:
                    for cls in r.boxes.cls.tolist():
                        name = r.names[int(cls)]
                        class_counts[name] = class_counts.get(name, 0) + 1

            if class_counts:
                fig, ax = plt.subplots()
                ax.bar(class_counts.keys(), class_counts.values())
                ax.set_title("Objects Detected")
                ax.tick_params(axis='x', rotation=45)
                st.pyplot(fig)
            else:
                st.write("No objects detected.")

# -------------------- CHATGPT CORNER --------------------
st.markdown("""
<div class="glass slide-right" style="margin-top:30px;">
<h3>💬Project History</h3>
</div>
""", unsafe_allow_html=True)

with st.expander("View Details"):
    st.markdown("""
• Custom dataset Model trained using **YOLOv8** for custom object detection

• Streamlit used for rapid web UI

• Displayed detected objects with bounding boxes, labels, and count charts

• Implemented caching for faster model loading and smoother UI experience.


**Future Improvements**
- Webcam detection
- Video upload
- Export results
- Confidence tuning
""")

# -------------------- CREDIT --------------------
st.markdown("""
<div class="glass slide-up credit">
Designed & Developed by <b>Haseeb Qaiser</b>
</div>
""", unsafe_allow_html=True)
