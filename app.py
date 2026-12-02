import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# Class names must follow the same order used during training
class_names = [
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus',
    'Tomato_healthy'
]


# Load improved trained model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "best_plant_disease_model.keras"
    )
    return model


model = load_model()


# Streamlit interface
st.title("🌿 Plant Disease Detection")

st.write(
    "Upload a plant leaf image and the model will predict the disease."
)

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        width=350
    )

    # Resize image
    img = image.resize((224, 224))

    # Convert image into NumPy array
    img_array = np.array(img)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Apply MobileNetV2 preprocessing
    img_array = preprocess_input(img_array.astype(np.float32))

    # Generate predictions
    predictions = model.predict(img_array, verbose=0)

    # Get predicted class
    predicted_index = np.argmax(predictions[0])

    confidence = np.max(predictions[0]) * 100

    predicted_class = class_names[predicted_index]

    # Make label readable
    display_name = predicted_class.replace("___", " - ")
    display_name = display_name.replace("__", " ")
    display_name = display_name.replace("_", " ")

    st.success(
        f"Prediction: {display_name}"
    )

    st.info(
        f"Confidence: {confidence:.2f}%"
    )

    # Display Top 3 predictions
    st.subheader("Top 3 Predictions")

    top_3_indices = np.argsort(predictions[0])[-3:][::-1]

    for idx in top_3_indices:

        class_name = class_names[idx]

        class_name = class_name.replace("___", " - ")
        class_name = class_name.replace("__", " ")
        class_name = class_name.replace("_", " ")

        probability = predictions[0][idx] * 100

        st.write(
            f"**{class_name}**: {probability:.2f}%"
        )
