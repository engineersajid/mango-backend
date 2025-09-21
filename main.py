from fastapi import FastAPI, File, UploadFile
import uvicorn
import tensorflow as tf
import numpy as np
from PIL import Image
import json

app = FastAPI()

# --- Load model, labels, mango info ---
MODEL_PATH = "models/mango_model.keras"
LABELS_PATH = "models/labels.txt"
INFO_PATH = "models/mangoinfo.json"

model = tf.keras.models.load_model(MODEL_PATH)

with open(LABELS_PATH, "r") as f:
    labels = [line.strip() for line in f.readlines()]

with open(INFO_PATH, "r") as f:
    mango_info = json.load(f)

# --- Prediction function ---
def preprocess_image(image: Image.Image, target_size=(224, 224)):
    image = image.resize(target_size)
    img_array = np.array(image) / 255.0
    return np.expand_dims(img_array, axis=0)

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        img = Image.open(file.file).convert("RGB")
        img = preprocess_image(img)
        predictions = model.predict(img)[0]
        top_index = int(np.argmax(predictions))
        confidence = float(predictions[top_index])

        label = labels[top_index]
        info = mango_info.get(label, {
            "origin": "Unknown",
            "taste": "Unknown",
            "season": "Unknown",
            "description": "This mango is not in our database."
        })

        return {
            "predicted_label": label,
            "confidence": round(confidence, 2),
            "info": info
        }
    except Exception as e:
        return {"error": str(e)}

# For local run
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
