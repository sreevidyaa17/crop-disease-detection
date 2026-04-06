from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load trained model
model = load_model("models/trained_model.h5")

# Class labels (same order as training)
class_names = ['Healthy', 'Mosaic', 'RedRot', 'Rust', 'Yellow']


def predict(img_path):
    # Load and preprocess image
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)

    # Get top prediction
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    return class_names[class_index], confidence