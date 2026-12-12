"""Hugging Face model and chemistry helpers for the solubility website."""

import base64
from difflib import get_close_matches
import os
from io import BytesIO
from urllib.parse import quote

import requests
import torch
import truststore
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))
HF_CACHE_FOLDER = os.path.join(PROJECT_FOLDER, "hf_cache")
HF_MODEL_NAME = "khanfs/ChemSolubilityBERTa"
PUBCHEM_NAME_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
    "{name}/property/SMILES/TXT"
)
COMMON_MOLECULES = [
    "acetaminophen",
    "acetic acid",
    "aspirin",
    "benzene",
    "caffeine",
    "cholesterol",
    "citric acid",
    "ethanol",
    "glucose",
    "ibuprofen",
    "methanol",
    "morphine",
    "nicotine",
    "penicillin",
    "sucrose",
]

# Use the computer's trusted certificates for Hugging Face and PubChem.
truststore.inject_into_ssl()


def load_huggingface_model():
    """Download once, cache locally, and return ChemSolubilityBERTa."""
    print(f"Loading {HF_MODEL_NAME} from Hugging Face...")
    tokenizer = AutoTokenizer.from_pretrained(
        HF_MODEL_NAME,
        cache_dir=HF_CACHE_FOLDER,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        HF_MODEL_NAME,
        cache_dir=HF_CACHE_FOLDER,
    )
    model.eval()
    return model, tokenizer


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


def suggest_molecule_name(name):
    """Return the closest familiar molecule name, when one is similar."""
    matches = get_close_matches(name.lower(), COMMON_MOLECULES, n=1, cutoff=0.55)
    return matches[0] if matches else None


def molecule_image_data_url(molecule):
    """Draw an RDKit molecule and return it as an embeddable PNG data URL."""
    image = Draw.MolToImage(molecule, size=(360, 260))
    image_bytes = BytesIO()
    image.save(image_bytes, format="PNG")
    encoded_image = base64.b64encode(image_bytes.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded_image}"


def predict_molecule(model, tokenizer, smiles):
    """Predict logS with ChemSolubilityBERTa and calculate display values."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("That does not appear to be a valid SMILES string.")

    canonical_smiles = Chem.MolToSmiles(molecule)
    model_inputs = tokenizer(
        canonical_smiles,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    with torch.no_grad():
        model_output = model(**model_inputs)
    log_solubility = float(model_output.logits.squeeze().item())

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
        "model_name": HF_MODEL_NAME,
    }
