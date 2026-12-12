"""Hugging Face model and chemistry helpers for the solubility website."""

import base64
from difflib import get_close_matches
import os
from io import BytesIO
from urllib.parse import quote

import numpy
import onnxruntime
import requests
import truststore
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
from tokenizers import Tokenizer


PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))
ONNX_FOLDER = os.path.join(PROJECT_FOLDER, "onnx_model")
HF_MODEL_NAME = "khanfs/ChemSolubilityBERTa"
PUBCHEM_NAME_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
    "{name}/property/SMILES/TXT"
)
PUBCHEM_AUTOCOMPLETE_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/autocomplete/compound/"
    "{prefix}/json?limit={limit}"
)
COMMON_MOLECULES = [
    "acetaminophen",
    "acetic acid",
    "acetone",
    "adenine",
    "adrenaline",
    "alanine",
    "ammonia",
    "aniline",
    "ascorbic acid",
    "aspartame",
    "aspirin",
    "atropine",
    "benzaldehyde",
    "benzene",
    "benzoic acid",
    "butane",
    "butanol",
    "caffeine",
    "camphor",
    "capsaicin",
    "carbon dioxide",
    "chloroform",
    "cholesterol",
    "citric acid",
    "codeine",
    "cortisol",
    "creatine",
    "cysteine",
    "diethyl ether",
    "dopamine",
    "estradiol",
    "ethane",
    "ethanol",
    "ethylene",
    "ethylene glycol",
    "folic acid",
    "formaldehyde",
    "formic acid",
    "fructose",
    "glucose",
    "glutamic acid",
    "glycerol",
    "glycine",
    "guanine",
    "hexane",
    "histamine",
    "hydrogen peroxide",
    "ibuprofen",
    "indole",
    "isopropanol",
    "lactic acid",
    "lactose",
    "leucine",
    "limonene",
    "lysine",
    "malic acid",
    "mannitol",
    "melatonin",
    "menthol",
    "methane",
    "methanol",
    "morphine",
    "naphthalene",
    "nicotine",
    "nitrobenzene",
    "norepinephrine",
    "octane",
    "oleic acid",
    "oxalic acid",
    "palmitic acid",
    "penicillin",
    "phenol",
    "phenylalanine",
    "propane",
    "pyridine",
    "pyruvic acid",
    "quercetin",
    "quinine",
    "resveratrol",
    "riboflavin",
    "salicylic acid",
    "serotonin",
    "stearic acid",
    "styrene",
    "sucrose",
    "sulfuric acid",
    "tartaric acid",
    "testosterone",
    "theobromine",
    "thymine",
    "toluene",
    "tryptophan",
    "tyrosine",
    "uracil",
    "urea",
    "uric acid",
    "valine",
    "vanillin",
    "water",
    "xylitol",
]

# Use the computer's trusted certificates for Hugging Face and PubChem.
truststore.inject_into_ssl()


def load_solubility_model():
    """Load the ChemSolubilityBERTa copy stored in the onnx_model folder.

    The model was exported from Hugging Face to the ONNX format, which lets
    the website run it without PyTorch. That keeps the install small enough
    to deploy, and means nothing is downloaded when the site starts.
    """
    print("Loading the ChemSolubilityBERTa model...")
    model = onnxruntime.InferenceSession(
        os.path.join(ONNX_FOLDER, "model.onnx"),
        providers=["CPUExecutionProvider"],
    )
    tokenizer = Tokenizer.from_file(os.path.join(ONNX_FOLDER, "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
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
            "PubChem could not be reached. Check your internet connection "
            "and try again."
        ) from request_error

    if response.status_code == 404:
        raise ValueError(
            f"PubChem could not find a molecule named '{name}'. "
            "Check the spelling, or try another name for it."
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
    if matches:
        return matches[0]
    return None


def ask_pubchem_for_names(typed_text, limit):
    """Ask PubChem for molecule names that begin with the text typed so far."""
    # Ask for extra names, because suggest_molecules drops some of them below.
    url = PUBCHEM_AUTOCOMPLETE_URL.format(
        prefix=quote(typed_text, safe=""),
        limit=limit * 3,
    )

    try:
        response = requests.get(url, timeout=4)
        response.raise_for_status()
        answer = response.json()
    except requests.RequestException:
        # No internet, or PubChem is busy. The familiar names still work.
        return []
    except ValueError:
        # PubChem sent something that was not JSON.
        return []

    all_terms = answer.get("dictionary_terms", {})
    return all_terms.get("compound", [])


def suggest_molecules(typed_text, limit=8):
    """Return molecule names to offer while someone is still typing.

    Familiar names come first, so the search box still suggests something
    when PubChem is slow or unreachable. PubChem then fills the rest.
    """
    typed_text = typed_text.strip()
    if not typed_text:
        return []

    typed_lowercase = typed_text.lower()

    familiar_names = []
    for molecule in COMMON_MOLECULES:
        if molecule.startswith(typed_lowercase):
            familiar_names.append(molecule)

    pubchem_names = ask_pubchem_for_names(typed_text, limit)

    suggestions = []
    names_already_added = []
    for name in familiar_names + pubchem_names:
        # Only offer a name that starts with what was typed, so the list
        # always reads as a continuation of the word in the box.
        if not name.lower().startswith(typed_lowercase):
            continue
        if name.lower() in names_already_added:
            continue

        names_already_added.append(name.lower())
        suggestions.append(name)

    return suggestions[:limit]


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
    encoded = tokenizer.encode(canonical_smiles)

    # The model expects whole batches, so wrap each list in another list.
    model_inputs = {
        "input_ids": numpy.array([encoded.ids], dtype=numpy.int64),
        "attention_mask": numpy.array([encoded.attention_mask], dtype=numpy.int64),
    }
    model_output = model.run(None, model_inputs)
    log_solubility = float(model_output[0][0][0])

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
