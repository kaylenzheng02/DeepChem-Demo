"""Train a neural network to predict how soluble a molecule is in water.

This example uses DeepChem's Delaney (ESOL) dataset. Each molecule is turned
into a numerical fingerprint, and the model learns to predict its measured
log solubility in moles per litre.
"""

import os

import deepchem as dc
import numpy as np
import pandas as pd
import torch
import truststore
from deepchem.models.fcnet import MultitaskRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Use the computer's trusted security certificates when downloading the data.
truststore.inject_into_ssl()

# Random seeds make the results more consistent each time the program runs.
np.random.seed(0)
torch.manual_seed(0)


# ---------------------------------------------------------------------------
# 1. Load the dataset
# ---------------------------------------------------------------------------
print("Loading and preparing the ESOL dataset...")

tasks, datasets, transformers = dc.molnet.load_delaney(
    featurizer="ECFP",       # Represent each molecule with 1,024 numbers.
    splitter="scaffold",     # Separate molecules by chemical structure.
)

# The training set teaches the model. The test set checks it on unseen data.
# A validation set is also provided, although this simple example does not use it.
train_dataset, validation_dataset, test_dataset = datasets


# ---------------------------------------------------------------------------
# 2. Create the neural network
# ---------------------------------------------------------------------------
model = MultitaskRegressor(
    n_tasks=len(tasks),       # There is one value to predict: solubility.
    n_features=1024,          # Each ECFP fingerprint contains 1,024 features.
    layer_sizes=[1000],       # One hidden layer containing 1,000 neurons.
    dropouts=0.2,             # Drop 20% of neurons during training to reduce overfitting.
    learning_rate=0.001,      # Controls how quickly the model learns.
)


# ---------------------------------------------------------------------------
# 3. Train the model
# ---------------------------------------------------------------------------
print("Training the model...")
model.fit(train_dataset, nb_epoch=30)


# ---------------------------------------------------------------------------
# 4. Evaluate the model
# ---------------------------------------------------------------------------
# Lower RMSE and MAE scores are better. A higher R2 score is better.
metrics = [
    dc.metrics.Metric(dc.metrics.rms_score, name="RMSE"),
    dc.metrics.Metric(dc.metrics.mae_score, name="MAE"),
    dc.metrics.Metric(dc.metrics.r2_score, name="R2"),
]

train_scores = model.evaluate(train_dataset, metrics, transformers)
test_scores = model.evaluate(test_dataset, metrics, transformers)


# ---------------------------------------------------------------------------
# 5. Load predictions from the original ESOL formula for comparison
# ---------------------------------------------------------------------------
csv_path = os.path.join(
    dc.utils.data_utils.get_data_dir(),
    "delaney-processed.csv",
)
original_data = pd.read_csv(csv_path)
original_data = original_data.drop_duplicates(subset="smiles")
original_data = original_data.set_index("smiles")

# Select the test molecules in the same order used by DeepChem.
test_smiles = list(test_dataset.ids)
esol_predictions = original_data.loc[
    test_smiles,
    "ESOL predicted log solubility in mols per litre",
].values
measured_values = original_data.loc[
    test_smiles,
    "measured log solubility in mols per litre",
].values

esol_scores = {
    "RMSE": np.sqrt(mean_squared_error(measured_values, esol_predictions)),
    "MAE": mean_absolute_error(measured_values, esol_predictions),
    "R2": r2_score(measured_values, esol_predictions),
}


# ---------------------------------------------------------------------------
# 6. Print a comparison table
# ---------------------------------------------------------------------------
print(f"\nTest results ({len(test_smiles)} molecules)")
print(f"{'Method':<28}{'RMSE':>8}{'MAE':>8}{'R2':>8}")
print("-" * 52)
print(
    f"{'ESOL formula (2004)':<28}"
    f"{esol_scores['RMSE']:>8.3f}"
    f"{esol_scores['MAE']:>8.3f}"
    f"{esol_scores['R2']:>8.3f}"
)
print(
    f"{'Neural network + ECFP':<28}"
    f"{test_scores['RMSE']:>8.3f}"
    f"{test_scores['MAE']:>8.3f}"
    f"{test_scores['R2']:>8.3f}"
)
print(f"\nTraining RMSE: {train_scores['RMSE']:.3f}")


# ---------------------------------------------------------------------------
# 7. Predict the solubility of a few familiar molecules
# ---------------------------------------------------------------------------
new_molecules = {
    "ethanol": "CCO",
    "aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
    "naphthalene": "C1=CC=C2C=CC=CC2=C1",
}

# New molecules must be represented in the same way as the training molecules.
fingerprint_maker = dc.feat.CircularFingerprint(size=1024)
new_fingerprints = fingerprint_maker.featurize(list(new_molecules.values()))
scaled_predictions = model.predict_on_batch(new_fingerprints)
solubility_predictions = dc.trans.undo_transforms(
    scaled_predictions,
    transformers,
)

print("\nPredicted log solubility (mol/L):")
for molecule_name, prediction in zip(new_molecules, solubility_predictions):
    predicted_value = float(prediction.ravel()[0])
    print(f"  {molecule_name:<12} -> {predicted_value:.2f}")


# ---------------------------------------------------------------------------
# 8. Create a graph of predicted values versus measured values
# ---------------------------------------------------------------------------
try:
    import matplotlib

    # Save the graph to a file instead of opening a window.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_predictions = model.predict(test_dataset)
    model_predictions = dc.trans.undo_transforms(
        model_predictions,
        transformers,
    ).ravel()

    figure, axes = plt.subplots(figsize=(6, 6))
    axes.scatter(
        measured_values,
        esol_predictions,
        alpha=0.6,
        label="ESOL formula",
    )
    axes.scatter(
        measured_values,
        model_predictions,
        alpha=0.6,
        label="Neural network + ECFP",
    )

    # Draw a dashed line showing where perfect predictions would appear.
    lowest_value = min(
        measured_values.min(),
        esol_predictions.min(),
        model_predictions.min(),
    ) - 0.5
    highest_value = max(
        measured_values.max(),
        esol_predictions.max(),
        model_predictions.max(),
    ) + 0.5
    axes.plot(
        [lowest_value, highest_value],
        [lowest_value, highest_value],
        "k--",
        linewidth=1,
        label="Perfect prediction",
    )

    axes.set_xlabel("Measured log solubility (mol/L)")
    axes.set_ylabel("Predicted log solubility (mol/L)")
    axes.set_title("Test set: predicted versus measured")
    axes.legend()

    figure.savefig("predicted_vs_measured.png", dpi=150, bbox_inches="tight")
    print("\nSaved graph to predicted_vs_measured.png")
except ImportError:
    print("\nSkipping graph: install matplotlib to enable it.")
