# DeepChem Solubility Predictor

This beginner project trains a neural network on the Delaney ESOL dataset and
uses a Flask website to predict a molecule's water solubility from its familiar
name or SMILES string. Molecule names are resolved through PubChem.

The result includes:

- a 2D drawing of the molecule;
- predicted log solubility (`logS`);
- predicted solubility in `mol/L` and `g/L`;
- molecular weight and a rough solubility category; and
- the model's RMSE, MAE, and R² test scores.

## Setup

Use Python 3.12 on Windows:

```powershell
py -3.12 -m venv deepchem-env
.\deepchem-env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Train or evaluate the model

```powershell
python train_model.py
```

The first run trains and saves the model. Later runs restore the checkpoint and
update its evaluation metadata. To deliberately train a new model, run:

```powershell
python train_model.py --force --epochs 30
```

## Start the website

```powershell
python app.py
```

Then open <http://127.0.0.1:5000> and enter `ethanol`, `aspirin`, or `caffeine`.
The default name lookup needs an internet connection. Advanced users can select
SMILES and enter a structure directly without a PubChem lookup.

`test_deepchem.py` is a separate learning script that demonstrates the full
dataset, training, evaluation, baseline comparison, and graphing process.

## Important limitation

This is an educational estimate, not a laboratory result. Temperature, pH,
salt form, and crystal structure can substantially affect real solubility.
