# Solubility Search

This beginner Flask project predicts a molecule's water solubility from its
familiar name or SMILES string. Names are resolved through PubChem, then the
SMILES structure is sent through the Hugging Face
[`khanfs/ChemSolubilityBERTa`](https://huggingface.co/khanfs/ChemSolubilityBERTa)
model.

The result includes:

- a 2D drawing of the molecule;
- predicted log solubility (`logS`);
- predicted solubility in `mol/L` and `g/L`;
- molecular weight and a rough solubility category; and
- a Google-inspired search-results interface with live name suggestions
  from PubChem.

## Setup

Use Python 3.12 on Windows:

```powershell
py -3.12 -m venv deepchem-env
.\deepchem-env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Start the website

```powershell
python app.py
```

Then open <http://127.0.0.1:5000> and enter `ethanol`, `aspirin`, or `caffeine`.
The first launch downloads approximately 177 MB of model files into the ignored
`hf_cache` folder. Later launches reuse that local cache. Molecule-name lookup
and the search suggestions both need an internet connection.

No training is required for the website. `test_deepchem.py` remains as a
separate learning example that demonstrates local DeepChem training,
evaluation, baseline comparison, and graphing. It needs some heavier
packages, so install those only if you want to run it:

```powershell
python -m pip install -r requirements-training.txt
```

## Important limitation

ChemSolubilityBERTa is a prototype, and this website provides an educational
estimate rather than a laboratory result. Temperature, pH, salt form, and
crystal structure can substantially affect real solubility.

## Image credit

The Tibetan fox (`Vulpes ferrilata`) avatar in the header is cropped from a
[photograph by James Eaton](https://commons.wikimedia.org/wiki/File:Tibetan_Fox_(Vulpes_ferrilata).jpg)
on Wikimedia Commons, released under CC0 (public domain dedication).
