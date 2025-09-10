# flask flask-cors scikit-learn nltk networkx

import os

is_dev = os.environ.get("ENVIRONMENT") != "production"
# if is_dev:
# import env

from flask import Flask, request, jsonify
from flask_cors import CORS

import services

app = Flask(__name__)
CORS(app)


@app.route("/", methods=["GET"])
def hello():
    return jsonify({"message": "Hello from Basic Summary Extractor"})


@app.route("/summarize", methods=["POST"])
def summarize():
    try:
        data = request.get_json()
        text = data["text"]
        summary = services.summarize(text)
        return jsonify({"summary": summary})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(e)
        return jsonify({"error": "Something went wrong"}), 500


if __name__ == "__main__":
    app.run(debug=is_dev, host="0.0.0.0")
