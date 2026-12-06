# API test checklist
#
# TODO: Test a valid batch request and the response shape.
# TODO: Test missing, empty, and invalid text inputs.
# TODO: Test the chosen batch-size and text-length limits.
# TODO: Test timeout and embedding-error behavior.
# TODO: Verify responses preserve the order or identifiers of the input texts.
#
# Example request body:
#     {"texts": ["alpha", "beta"]}
#
# Prefer checking observable status codes and response data over implementation
# details such as which internal helper was called.
from fastapi.testclient import TestClient

from app.main import app


def test_embeddings_returns_json_array_for_batch():
    with TestClient(app) as client:
        response = client.post(
            "/embeddings",
            json={"texts": ["alpha", "beta"]},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert [item["text"] for item in response.json()] == ["alpha", "beta"]
