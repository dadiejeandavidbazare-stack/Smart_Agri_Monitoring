import os
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = FastAPI(title="Agronova Apollo - API d'Inférence IA")

# Configuration CORS pour permettre au Frontend de communiquer avec l'API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Permet les connexions de n'importe où sur le Cloud
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Les 38 classes du modèle, dans l'ordre de ses sorties
from classes import CLASSES

# 2. Chargement du modèle MobileNetV2
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_mobilenetv2_plants.h5")

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"✅ Modèle {MODEL_PATH} chargé avec succès !")
except Exception as e:
    print(f"❌ Erreur lors du chargement du modèle : {e}")
    model = None

@app.get("/")
def read_root():
    return {
        "status": "Opérationnel",
        "moteur_ia": "MobileNetV2",
        "environnement": "Cloud Évolutif"
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        return {"status": "error", "message": "Le modèle IA n'est pas disponible sur le serveur."}

    try:
        # Lire l'image envoyée par le client Streamlit
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')

        # Même prétraitement qu'à l'entraînement : 224x224, valeurs ramenées dans [0,1]
        image = image.resize((224, 224))
        img_array = np.array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array)
        class_id = int(np.argmax(predictions[0]))
        code, label = CLASSES[class_id]

        return {
            "status": "success",
            "class_id": class_id,
            "class_code": code,
            "class_name": label,
            "confidence": float(predictions[0][class_id]),  # entre 0 et 1
        }

    except Exception as e:
        return {"status": "error", "message": f"Erreur lors du traitement de l'image : {e}"}

# 3. Lancement du serveur avec adaptation dynamique pour l'Open Cloud
if __name__ == "__main__":
    # Render ou toute autre plateforme attribue un PORT dynamiquement
    port = int(os.environ.get("PORT", 8000))
    # On écoute sur 0.0.0.0 pour être visible depuis l'extérieur du réseau local
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=port)