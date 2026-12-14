"""Flask routes for the local application and JSON API."""

from pathlib import Path
from zipfile import BadZipFile

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from .data import clean
from .io import LOG, event
from .models import Index, Ranking
from .ranking import MAX_QUERY, MAX_RESULTS, rank

PUBLIC_FIELDS = (
    "id",
    "name",
    "state",
    "locality",
    "categories",
    "description",
    "latitude",
    "longitude",
    "rating",
    "source_urls",
    "source_revision",
    "collected_at",
    "license",
    "score",
    "evidence",
)


def create_app(
    catalogue: Path, artifact: Path, settings: Ranking, default_model: str = "lexical"
) -> Flask:
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=16_384, DEBUG=False)
    index = None
    try:
        index = Index(catalogue, artifact, expected_seed=settings.seed)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ImportError,
        RuntimeError,
        BadZipFile,
        EOFError,
    ):
        LOG.exception("Retrieval index could not be loaded")
    if index is not None and default_model not in index.modes:
        raise ValueError(f"Unavailable default model: {default_model}")

    @app.after_request
    def headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; base-uri 'self'; "
            "frame-ancestors 'none'; form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def recommend(payload: dict) -> list[dict]:
        if set(payload) - {"query", "state", "category", "limit", "model"}:
            raise ValueError("Unsupported input field")
        query = payload.get("query", "")
        state = payload.get("state", "")
        category = payload.get("category", "")
        model = payload.get("model", default_model)
        limit = payload.get("limit", 5)
        if any(not isinstance(value, str) for value in (query, state, category, model)):
            raise ValueError("Query, state, category and model must be text")
        if len(state) > 100 or len(category) > 100 or len(model) > 30:
            raise ValueError("Filter value is too long")
        state, category = clean(state), clean(category)
        if state and state.casefold() not in {value.casefold() for value in index.states}:
            raise ValueError("Unknown state or union territory")
        if category and category.casefold() not in {value.casefold() for value in index.categories}:
            raise ValueError("Unknown destination category")
        results = rank(
            index, settings, query, state=state, category=category, limit=limit, mode=model
        )
        event("recommendations", model=model, count=len(results), filtered=bool(state or category))
        return [{key: row[key] for key in PUBLIC_FIELDS} for row in results]

    @app.get("/health")
    def health():
        if index is None:
            return jsonify(status="unavailable"), 503
        return jsonify(status="ok", catalogue_size=len(index.rows), models=index.modes)

    @app.post("/api/recommendations")
    def recommendations():
        if index is None:
            return jsonify(error="Recommendation index is unavailable"), 503
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Expected a JSON object"), 400
        try:
            return jsonify(results=recommend(payload))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        if request.path == "/api/recommendations":
            return jsonify(error="Request body is too large"), 413
        return "Request body is too large", 413

    @app.route("/", methods=["GET", "POST"])
    def home():
        submitted = request.method == "POST"
        default = {"query": "", "state": "", "category": "", "limit": 5, "model": default_model}
        form = dict(default)
        results, error, status = [], None, 200
        if index is None:
            error, status = (
                "The destination index is unavailable. Build the local artifacts and restart.",
                503,
            )
        elif submitted:
            form.update({key: request.form.get(key, value) for key, value in default.items()})
            try:
                raw = str(form["limit"])
                if not raw.isascii() or not raw.isdecimal() or len(raw) > 2:
                    raise ValueError(f"Choose a result count from 1 to {MAX_RESULTS}.")
                form["limit"] = int(raw)
                results = recommend(form)
            except ValueError as exc:
                error, status = str(exc), 400
        return render_template(
            "index.html",
            form=form,
            results=results,
            submitted=submitted,
            states=index.states if index else [],
            categories=index.categories if index else [],
            models=index.modes if index else [],
            error=error,
            max_query=MAX_QUERY,
            max_results=MAX_RESULTS,
        ), status

    return app
