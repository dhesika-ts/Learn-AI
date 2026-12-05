# Keep runtime settings in one place instead of scattering constants.
#
# TODO: Configure a maximum number of concurrent embedding operations.
# TODO: Configure a per-operation timeout in seconds.
# TODO: Consider reading settings from environment variables for Docker.
MAX_CONCURRENCY = 5
TIMEOUT_SECONDS = 10
# Example setting names:
#     MAX_CONCURRENCY
#     TIMEOUT_SECONDS
#
# Choose safe defaults for local development and validate configured values.
