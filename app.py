"""Flask website for predicting molecular water solubility."""

import os

from flask import Flask, jsonify, render_template, request

from model_utils import (
    COMMON_MOLECULES,
    load_huggingface_model,
    predict_molecule,
    resolve_molecule_name,
    suggest_molecule_name,
    suggest_molecules,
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

    if request.method == "POST":
        query = request.form.get("query", "").strip()

        if not query:
            error = "Enter a molecule name first."
        elif len(query) > 500:
            error = "The molecule name must be 500 characters or fewer."
        else:
            try:
                smiles = resolve_molecule_name(query)
                result = predict_molecule(model, tokenizer, smiles)
                result["submitted_value"] = query
            except ValueError as prediction_error:
                error = str(prediction_error)
                if "could not find" in error.lower():
                    suggestion = suggest_molecule_name(query)

    return render_template(
        "index.html",
        query=query,
        result=result,
        error=error,
        suggestion=suggestion,
        common_molecules=COMMON_MOLECULES,
    )


@app.route("/suggest")
def suggest():
    """Return molecule name suggestions for the search box, as JSON."""
    typed_text = request.args.get("q", "")
    # Ignore anything past 100 characters; nobody types a longer name.
    typed_text = typed_text[:100]
    return jsonify(suggest_molecules(typed_text))


if __name__ == "__main__":
    # Set FLASK_DEBUG=1 when you intentionally want development debug mode.
    debug_mode = os.environ.get("FLASK_DEBUG") == "1"
    app.run(debug=debug_mode, use_reloader=False)
