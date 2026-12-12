"""Entry point that Vercel uses to serve the Flask website.

Vercel runs this file instead of app.py, so it adds the project folder to
the import path and then hands Vercel the Flask application object.
"""

import os
import sys

PROJECT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_FOLDER)

from app import app
