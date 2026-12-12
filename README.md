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
Nothing is downloaded at startup. The model ships with the project in the
`onnx_model` folder, so the site works offline apart from the PubChem lookups:
molecule names and search suggestions both need an internet connection.

No training is required for the website. `test_deepchem.py` remains as a
separate learning example that demonstrates local DeepChem training,
evaluation, baseline comparison, and graphing. It needs some heavier
packages, so install those only if you want to run it:

```powershell
python -m pip install -r requirements-training.txt
```

## The bundled model

The website runs ChemSolubilityBERTa through
[ONNX Runtime](https://onnxruntime.ai/) rather than PyTorch. The model was
exported from Hugging Face to ONNX and then quantised to 8-bit integers,
which takes it from 168 MB to 43 MB and removes PyTorch, a dependency of
several gigabytes, from the install.

Quantising trades a very small amount of precision for that saving. Measured
across twenty molecules, predictions move by at most 0.03 logS and by 0.011
on average, against a model whose own error on the ESOL dataset is around
0.6 logS.

## Deploying to Vercel

This branch carries the files Vercel needs: `api/index.py` as the entry
point, `vercel.json` to route every request to it, and `.python-version` to
pin Python 3.12. Import the repository at [vercel.com/new](https://vercel.com/new),
leave the root directory as `./`, and set the framework preset to "Other".

PyTorch is what makes a plain install too large for Vercel, which is why this
branch uses ONNX Runtime instead.

## Important limitation

ChemSolubilityBERTa is a prototype, and this website provides an educational
estimate rather than a laboratory result. Temperature, pH, salt form, and
crystal structure can substantially affect real solubility.

## Image credit

The Tibetan fox (`Vulpes ferrilata`) avatar in the header is cropped from a
[photograph by James Eaton](https://commons.wikimedia.org/wiki/File:Tibetan_Fox_(Vulpes_ferrilata).jpg)
on Wikimedia Commons, released under CC0 (public domain dedication).
