"""Flask website for predicting molecular water solubility."""

import os

from flask import Flask, render_template, request

from model_utils import (
    load_model_and_metadata,
    predict_molecule,
    resolve_molecule_name,
)


app = Flask(__name__)
model, model_metadata = load_model_and_metadata()


@app.route("/", methods=["GET", "POST"])
def home():
    """Display the input form and handle submitted molecules."""
    result = None
    error = None
    query = ""
    input_type = "name"

    if request.method == "POST":
        query = request.form.get("query", "").strip()
        input_type = request.form.get("input_type", "name")

        if not query:
            error = "Enter a molecule name or SMILES string first."
        elif len(query) > 500:
            error = "The molecule input must be 500 characters or fewer."
        elif input_type not in {"name", "smiles"}:
            error = "Choose molecule name or SMILES as the input type."
        else:
            try:
                smiles = (
                    resolve_molecule_name(query)
                    if input_type == "name"
                    else query
                )
                result = predict_molecule(model, model_metadata, smiles)
                result["submitted_value"] = query
                result["input_type"] = input_type
            except ValueError as prediction_error:
                error = str(prediction_error)

    return render_template(
        "index.html",
        query=query,
        input_type=input_type,
        result=result,
        error=error,
        metrics=model_metadata["test_metrics"],
        test_molecules=model_metadata["test_molecules"],
    )


if __name__ == "__main__":
    # Set FLASK_DEBUG=1 when you intentionally want development debug mode.
    debug_mode = os.environ.get("FLASK_DEBUG") == "1"
    app.run(debug=debug_mode, use_reloader=False)
