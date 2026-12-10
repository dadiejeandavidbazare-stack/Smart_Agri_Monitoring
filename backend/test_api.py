"""Vérifie que l'API reprend les 38 classes du modèle, dans le bon ordre.  Lancer : pytest backend"""
import io
import json
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app_ia_api
from classes import CLASSES

HERE = Path(__file__).resolve().parent
CODES = [code for code, _ in CLASSES]


def test_38_classes_uniques_en_ordre_alphabetique():
    assert len(CLASSES) == 38
    assert len(set(CODES)) == 38 and len({label for _, label in CLASSES}) == 38
    assert CODES == sorted(CODES)


def test_autant_de_classes_que_de_sorties_du_modele():
    with h5py.File(HERE / "model_mobilenetv2_plants.h5") as f:
        config = json.loads(f.attrs["model_config"])
    units = [l["config"]["units"] for l in config["config"]["layers"] if l["class_name"] == "Dense"]
    assert units[-1] == len(CLASSES)


def test_memes_noms_que_le_jeu_de_donnees():
    out = subprocess.run(["git", "ls-tree", "--name-only", "HEAD", "data/raw/plantvillage dataset/color/"],
                         cwd=HERE.parent, capture_output=True, text=True, encoding="utf-8")
    folders = sorted(line.strip().strip('"').rsplit("/", 1)[-1] for line in out.stdout.splitlines() if line.strip())
    if not folders:
        pytest.skip("jeu de données absent de ce dépôt local")
    assert CODES == folders


@pytest.mark.parametrize("index", range(38))
def test_la_reponse_porte_le_bon_nom(monkeypatch, index):
    class FauxModele:
        def predict(self, x):
            assert x.shape == (1, 224, 224, 3) and x.max() <= 1.0
            return np.eye(38)[[index]]

    monkeypatch.setattr(app_ia_api, "model", FauxModele())
    png = io.BytesIO()
    Image.new("RGB", (64, 64), "green").save(png, format="PNG")
    r = TestClient(app_ia_api.app).post("/predict", files={"file": ("f.png", png.getvalue(), "image/png")}).json()
    assert r == {"status": "success", "class_id": index, "class_code": CODES[index],
                 "class_name": CLASSES[index][1], "confidence": 1.0}
