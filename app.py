import streamlit as st
import tensorflow as tf
import numpy as np
import cv2


model = tf.keras.models.load_model("plant_model.h5")

class_names = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Healthy",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Bacterial_spot"
]

disease_info = {
    "Tomato___Early_blight": {
        "description": "A fungal disease causing dark spots with concentric rings on older leaves.",
        "remedy": "Remove infected leaves and use a recommended fungicide."
    },
    "Tomato___Late_blight": {
        "description": "A serious disease causing water-soaked lesions that spread rapidly.",
        "remedy": "Avoid overhead watering and apply copper-based fungicides."
    },
    "Tomato___Healthy": {
        "description": "The leaf is healthy with no visible disease symptoms.",
        "remedy": "No treatment needed. Continue proper plant care."
    },
    "Tomato___Leaf_Mold": {
        "description": "Causes yellow spots on upper leaf surfaces and mold growth underneath.",
        "remedy": "Improve air circulation and apply appropriate fungicide."
    },
    "Tomato___Septoria_leaf_spot": {
        "description": "Small circular spots with dark borders appear on lower leaves.",
        "remedy": "Remove affected leaves and avoid wetting foliage."
    },
    "Tomato___Bacterial_spot": {
        "description": "Causes small, dark, water-soaked spots on leaves and fruits.",
        "remedy": "Use disease-free seeds and apply copper sprays."
    }
}


st.title("🌱 AI-Based Plant Disease Detection")
st.write("Upload a leaf image to detect plant disease")

uploaded_file = st.file_uploader("Choose a leaf image", type=["jpg", "png", "jpeg"])
if uploaded_file is not None:
    uploaded_file.seek(0)

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)

    if file_bytes.size == 0:
        st.error("❌ Error: Uploaded file is empty or invalid.")
    else:
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            st.error("❌ Error: OpenCV cannot read this image. Try JPG or PNG.")
        else:

            st.image(img, caption="Uploaded Image", use_column_width=True)

            img = cv2.resize(img, (224, 224))
            img = img / 255.0
            img = img.reshape(1, 224, 224, 3)

            prediction = model.predict(img)

            predicted_class = class_names[np.argmax(prediction)]
            confidence = np.max(prediction) * 100

            st.success(f"🦠 Disease: {predicted_class}")
            st.info(f"📊 Confidence: {confidence:.2f}%")

            st.subheader("📖 Disease Description")
            st.write(disease_info[predicted_class]["description"])

            st.subheader("🩺 Basic Remedy Suggestion")
            st.write(disease_info[predicted_class]["remedy"])

