import io
import os
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, File, HTTPException, UploadFile
import numpy as np
from PIL import Image, ImageOps

os.makedirs("./models", exist_ok=True)

app = FastAPI()

# Убедитесь, что имя файла точно совпадает с тем, что лежит в папке ./models/
interpreter = Interpreter(model_path="./models/model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

with open("./models/labels.txt", "r", encoding="utf-8") as f:
    class_names = f.readlines()

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


@app.get("/list_models")
async def list_for_models():
    return {"message": os.listdir("./models")}


@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400, detail="Unsupported file format"
        )

    content = await file.read()
    image = Image.open(io.BytesIO(content)).convert("RGB")

    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
    data = np.expand_dims(normalized_image_array, axis=0)

    interpreter.set_tensor(input_details[0]["index"], data)
    interpreter.invoke()

    prediction = interpreter.get_tensor(output_details[0]["index"])[0]
    index = int(np.argmax(prediction))

    class_name = class_names[index][2:].strip()
    confidence_score = float(prediction[index])

    return {"class": class_name, "confidence": round(confidence_score, 4)}
