"""Les 38 classes du modèle, dans l'ordre de ses sorties.

L'entraînement (notebooks/03_model_training.ipynb) utilise flow_from_directory, qui numérote les
classes selon l'ordre alphabétique (sorted) des dossiers du jeu PlantVillage : cet ordre ne doit pas changer.
Chaque entrée : (nom du dossier, libellé français affiché).
"""

CLASSES = [
    ("Apple___Apple_scab", "Pommier : tavelure"),
    ("Apple___Black_rot", "Pommier : pourriture noire"),
    ("Apple___Cedar_apple_rust", "Pommier : rouille grillagée du genévrier"),
    ("Apple___healthy", "Pommier : feuille saine"),
    ("Blueberry___healthy", "Myrtille : feuille saine"),
    ("Cherry_(including_sour)___Powdery_mildew", "Cerisier : oïdium"),
    ("Cherry_(including_sour)___healthy", "Cerisier : feuille saine"),
    ("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Maïs : cercosporiose (taches grises)"),
    ("Corn_(maize)___Common_rust_", "Maïs : rouille commune"),
    ("Corn_(maize)___Northern_Leaf_Blight", "Maïs : helminthosporiose du Nord"),
    ("Corn_(maize)___healthy", "Maïs : feuille saine"),
    ("Grape___Black_rot", "Vigne : pourriture noire (black rot)"),
    ("Grape___Esca_(Black_Measles)", "Vigne : esca"),
    ("Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Vigne : brûlure des feuilles (Isariopsis)"),
    ("Grape___healthy", "Vigne : feuille saine"),
    ("Orange___Haunglongbing_(Citrus_greening)", "Oranger : huanglongbing (greening)"),
    ("Peach___Bacterial_spot", "Pêcher : taches bactériennes"),
    ("Peach___healthy", "Pêcher : feuille saine"),
    ("Pepper,_bell___Bacterial_spot", "Poivron : taches bactériennes"),
    ("Pepper,_bell___healthy", "Poivron : feuille saine"),
    ("Potato___Early_blight", "Pomme de terre : alternariose"),
    ("Potato___Late_blight", "Pomme de terre : mildiou"),
    ("Potato___healthy", "Pomme de terre : feuille saine"),
    ("Raspberry___healthy", "Framboisier : feuille saine"),
    ("Soybean___healthy", "Soja : feuille saine"),
    ("Squash___Powdery_mildew", "Courge : oïdium"),
    ("Strawberry___Leaf_scorch", "Fraisier : brûlure des feuilles"),
    ("Strawberry___healthy", "Fraisier : feuille saine"),
    ("Tomato___Bacterial_spot", "Tomate : taches bactériennes"),
    ("Tomato___Early_blight", "Tomate : alternariose"),
    ("Tomato___Late_blight", "Tomate : mildiou"),
    ("Tomato___Leaf_Mold", "Tomate : cladosporiose"),
    ("Tomato___Septoria_leaf_spot", "Tomate : septoriose"),
    ("Tomato___Spider_mites Two-spotted_spider_mite", "Tomate : acariens (tétranyque tisserand)"),
    ("Tomato___Target_Spot", "Tomate : taches concentriques (target spot)"),
    ("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomate : virus des feuilles jaunes en cuillère"),
    ("Tomato___Tomato_mosaic_virus", "Tomate : virus de la mosaïque"),
    ("Tomato___healthy", "Tomate : feuille saine"),
]
