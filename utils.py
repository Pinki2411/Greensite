import numpy as np
from PIL import Image

IMG_SIZE = 224

# Class labels (adjust order if your dataset order is different)
CLASS_NAMES = [
    "Early Blight",
    "Late Blight",
    "Healthy"
]

def preprocess_image(image_bytes):
    image = Image.open(image_bytes).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image
