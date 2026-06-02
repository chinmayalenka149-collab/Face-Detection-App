import streamlit as st
import numpy as np
from PIL import Image, ImageOps

try:
    import cv2
except ImportError:
    cv2 = None

st.set_page_config(page_title="Face Detection App")

st.title("Face Detection App")
st.write("Upload an image and the app will detect faces with OpenCV.")

@st.cache_resource
def load_face_detector():
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    return cascade

@st.cache_data
def resize_image(image: Image.Image, max_size: int = 1024) -> Image.Image:
    if max(image.size) > max_size:
        image.thumbnail((max_size, max_size), Image.LANCZOS)
    return image

if cv2 is None:
    st.error(
        "OpenCV is not installed. Please install it with: `pip install opencv-python`."
    )
    st.stop()

face_cascade = load_face_detector()
if face_cascade.empty():
    st.error(
        "Failed to load the face detection model. "
        "Please reinstall OpenCV or check your environment."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = resize_image(image)

    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    with st.spinner("Detecting faces..."):
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

    result_img = img.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    if len(faces) > 0:
        st.image(result_img, caption="Detected Faces", use_container_width=True)
        st.success(f"Faces Detected: {len(faces)}")
    else:
        st.image(image, caption="No faces detected. Try a clearer image.", use_container_width=True)
        st.info("No faces were found in this image.")
