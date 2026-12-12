"""Flask website for predicting molecular water solubility."""

import os

import deepchem as dc
import numpy as np
import torch
import truststore
from deepchem.models.fcnet import MultitaskRegressor
from flask import Flask, render_template, request
from rdkit import Chem


truststore.inject_into_ssl()

# Create the Flask application.
app = Flask(__name__)

# Store the trained model beside this file so it can be reused.
PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER = os.path.join(PROJECT_FOLDER, "saved_model")


def load_or_train_model():
    """Restore a saved model, or train and save one if none exists yet."""
    np.random.seed(0)
    torch.manual_seed(0)

    print("Loading the ESOL dataset...")
    tasks, datasets, transformers = dc.molnet.load_delaney(
        featurizer="ECFP",
        splitter="scaffold",
    )
    train_dataset, _, _ = datasets

    solubility_model = MultitaskRegressor(
        n_tasks=len(tasks),
        n_features=1024,
        layer_sizes=[1000],
        dropouts=0.2,
        learning_rate=0.001,
        model_dir=MODEL_FOLDER,
    )

    # DeepChem names its PyTorch checkpoint files "checkpoint*.pt".
    saved_files = os.listdir(MODEL_FOLDER) if os.path.isdir(MODEL_FOLDER) else []
    has_checkpoint = any(name.startswith("checkpoint") for name in saved_files)

    if has_checkpoint:
        print("Restoring the saved model...")
        solubility_model.restore()
    else:
        print("No saved model found. Training for 30 epochs...")
        solubility_model.fit(train_dataset, nb_epoch=30)
        solubility_model.save_checkpoint()
        print(f"Saved the trained model in {MODEL_FOLDER}")

    return solubility_model, transformers


model, data_transformers = load_or_train_model()
fingerprint_maker = dc.feat.CircularFingerprint(size=1024)


def predict_solubility(smiles):
    """Return predicted log solubility for one valid SMILES string."""
    fingerprint = fingerprint_maker.featurize([smiles])
    scaled_prediction = model.predict_on_batch(fingerprint)
    prediction = dc.trans.undo_transforms(scaled_prediction, data_transformers)
    return float(prediction.ravel()[0])


@app.route("/", methods=["GET", "POST"])
def home():
    """Display the input form and handle submitted molecules."""
    prediction = None
    error = None
    smiles = ""

    if request.method == "POST":
        smiles = request.form.get("smiles", "").strip()

        if not smiles:
            error = "Enter a SMILES string first."
        elif Chem.MolFromSmiles(smiles) is None:
            error = "That does not appear to be a valid SMILES string."
        else:
            prediction = predict_solubility(smiles)

    return render_template(
        "index.html",
        smiles=smiles,
        prediction=prediction,
        error=error,
    )


if __name__ == "__main__":
    # use_reloader=False prevents the development server from loading the
    # machine-learning model twice.
    app.run(debug=True, use_reloader=False)
