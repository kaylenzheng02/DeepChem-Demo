"""Shared model and chemistry helpers for the solubility project."""

import base64
import json
import os
from io import BytesIO
from urllib.parse import quote

import deepchem as dc
import requests
import truststore
from deepchem.models.fcnet import MultitaskRegressor
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw


PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER = os.path.join(PROJECT_FOLDER, "saved_model")
METADATA_FILE = os.path.join(MODEL_FOLDER, "metadata.json")
FINGERPRINT_SIZE = 1024
PUBCHEM_NAME_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
    "{name}/property/SMILES/TXT"
)

# Use the computer's trusted certificates for PubChem HTTPS requests.
truststore.inject_into_ssl()


def create_model():
    """Create the same neural-network architecture for training or prediction."""
    return MultitaskRegressor(
        n_tasks=1,
        n_features=FINGERPRINT_SIZE,
        layer_sizes=[1000],
        dropouts=0.2,
        learning_rate=0.001,
        model_dir=MODEL_FOLDER,
    )


def has_saved_model():
    """Return True when the model folder contains a DeepChem checkpoint."""
    if not os.path.isdir(MODEL_FOLDER):
        return False
    return any(name.startswith("checkpoint") for name in os.listdir(MODEL_FOLDER))


def save_metadata(metadata):
    """Save normalization values and evaluation scores beside the model."""
    os.makedirs(MODEL_FOLDER, exist_ok=True)
    with open(METADATA_FILE, "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)


def load_model_and_metadata():
    """Restore the trained model and its supporting metadata."""
    if not has_saved_model():
        raise FileNotFoundError(
            "No trained model was found. Run 'python train_model.py' first."
        )
    if not os.path.isfile(METADATA_FILE):
        raise FileNotFoundError(
            "Model metadata is missing. Run 'python train_model.py' to create it."
        )

    with open(METADATA_FILE, encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    model = create_model()
    model.restore()
    return model, metadata


def solubility_category(log_solubility):
    """Return a simple, approximate category for a predicted logS value."""
    if log_solubility >= -1:
        return "Highly soluble"
    if log_solubility >= -2:
        return "Soluble"
    if log_solubility >= -3:
        return "Moderately soluble"
    if log_solubility >= -4:
        return "Slightly soluble"
    return "Poorly soluble"


def resolve_molecule_name(name):
    """Look up a molecule name in PubChem and return its SMILES structure."""
    encoded_name = quote(name, safe="")
    url = PUBCHEM_NAME_URL.format(name=encoded_name)

    try:
        response = requests.get(url, timeout=10)
    except requests.RequestException as request_error:
        raise ValueError(
            "PubChem could not be reached. Check your internet connection or "
            "try entering a SMILES string."
        ) from request_error

    if response.status_code == 404:
        raise ValueError(
            f"PubChem could not find a molecule named '{name}'. "
            "Check the spelling or try a SMILES string."
        )

    try:
        response.raise_for_status()
    except requests.RequestException as request_error:
        raise ValueError(
            "PubChem returned an error. Please try the molecule lookup again."
        ) from request_error

    smiles = response.text.strip().splitlines()[0]
    if not smiles or Chem.MolFromSmiles(smiles) is None:
        raise ValueError("PubChem returned a structure that could not be read.")
    return smiles


def molecule_image_data_url(molecule):
    """Draw an RDKit molecule and return it as an embeddable PNG data URL."""
    image = Draw.MolToImage(molecule, size=(360, 260))
    image_bytes = BytesIO()
    image.save(image_bytes, format="PNG")
    encoded_image = base64.b64encode(image_bytes.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded_image}"


def predict_molecule(model, metadata, smiles):
    """Predict solubility and calculate useful display values for one molecule."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("That does not appear to be a valid SMILES string.")

    canonical_smiles = Chem.MolToSmiles(molecule)
    featurizer = dc.feat.CircularFingerprint(size=FINGERPRINT_SIZE)
    fingerprint = featurizer.featurize([canonical_smiles])
    scaled_prediction = float(model.predict_on_batch(fingerprint).ravel()[0])

    # The training targets are normalized. Convert the network output back to logS.
    log_solubility = (
        scaled_prediction * float(metadata["target_standard_deviation"])
        + float(metadata["target_mean"])
    )
    molar_solubility = 10 ** log_solubility
    molecular_weight = float(Descriptors.MolWt(molecule))
    grams_per_litre = molar_solubility * molecular_weight

    return {
        "canonical_smiles": canonical_smiles,
        "log_solubility": log_solubility,
        "molar_solubility": molar_solubility,
        "molecular_weight": molecular_weight,
        "grams_per_litre": grams_per_litre,
        "category": solubility_category(log_solubility),
        "image_url": molecule_image_data_url(molecule),
    }
