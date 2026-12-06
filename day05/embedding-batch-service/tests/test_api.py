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
