import tensorflow as tf
print("Checking TensorFlow...")
model_path = "models/greensight_cnn.h5"
try:
    model = tf.keras.models.load_model(model_path)
    print("✅ Success! Model loaded.")
except Exception as e:
    print(f"❌ Error: {e}")