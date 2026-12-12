"""Flask website for predicting molecular water solubility."""

import os

from flask import Flask, render_template, request

from model_utils import (
    COMMON_MOLECULES,
    load_huggingface_model,
    predict_molecule,
    resolve_molecule_name,
    suggest_molecule_name,
)


app = Flask(__name__)
model, tokenizer = load_huggingface_model()


@app.route("/", methods=["GET", "POST"])
def home():
    """Display the input form and handle submitted molecules."""
    result = None
    error = None
    suggestion = None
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
                result = predict_molecule(model, tokenizer, smiles)
                result["submitted_value"] = query
                result["input_type"] = input_type
            except ValueError as prediction_error:
                error = str(prediction_error)
                if input_type == "name" and "could not find" in error.lower():
                    suggestion = suggest_molecule_name(query)

    return render_template(
        "index.html",
        query=query,
        input_type=input_type,
        result=result,
        error=error,
        suggestion=suggestion,
        common_molecules=COMMON_MOLECULES,
    )


if __name__ == "__main__":
    # Set FLASK_DEBUG=1 when you intentionally want development debug mode.
    debug_mode = os.environ.get("FLASK_DEBUG") == "1"
    app.run(debug=debug_mode, use_reloader=False)
