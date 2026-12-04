import numpy as np


# Step 1: Create 100,000 random vectors, each with 128 dimensions, plus one query.
# vectors has shape (100_000, 128); query has shape (128,).
rng = np.random.default_rng(42)
vectors = rng.random((100000, 128))
query = rng.random(128)


# Step 2: Implement dot-product similarity, cosine similarity, and L2 distance.
# TODO: Add vectorized calculations; avoid looping over individual vectors.
dot_product_similarity= vectors @ query
print("Dot product shape:", dot_product_similarity.shape)  # Should be (100_000,)

cosine_similarity= dot_product_similarity/ (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query))
print("Cosine similarity shape:", cosine_similarity.shape)  # Should be (100_000,)

l2_distance= np.linalg.norm(vectors - query, axis=1)
print("L2 distance shape:", l2_distance.shape)  # Should be (100_000,)

# Step 3: Normalize each data vector and the query.
# TODO: Normalize vectors along axis 1, and normalize query as a single vector.
# vectors remains shape (100_000, 128); query remains shape (128,).

normalized_vectors= vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
normalized_query= query / np.linalg.norm(query)

print("Normalized vectors shape:", normalized_vectors.shape)  # Should be (100_000, 128)
print("Normalized query shape:", normalized_query.shape)  # Should be (128,)

# Step 4: Calculate each metric against the query using matrix operations.
# TODO: Dot product: (100_000, 128) @ (128,) -> (100_000,).
# TODO: Cosine similarity: compute from normalized vectors and normalized query;
#       the result has shape (100_000,).
# TODO: L2 distance: subtract the query from each row, then reduce over the
#       128 dimensions; the final distances have shape (100_000,).
cosine_similarity_normalized= normalized_vectors @ normalized_query
print("Cosine similarity (normalized) shape:", cosine_similarity_normalized.shape)  # Should
l2_distance_normalized= np.linalg.norm(normalized_vectors - normalized_query, axis=1)
print("L2 distance (normalized) shape:", l2_distance_normalized.shape)  # Should be (100_000,)


# Step 5: Find the five best matches with np.argpartition().
# TODO: Similarities are largest-is-best; distances are smallest-is-best.
#       Select indices without fully sorting all 100,000 results.
best_matches= {
    "dot_product": np.argpartition(dot_product_similarity, -5)[-5:],
    "cosine_similarity": np.argpartition(cosine_similarity, -5)[-5:],
    "cosine_similarity_normalized": np.argpartition(cosine_similarity_normalized, -5)[-5:],
    "l2_distance": np.argpartition(l2_distance, 5)[:5],
    "l2_distance_normalized": np.argpartition(l2_distance_normalized, 5)[:5],
}
print("Best matches (dot product):", best_matches["dot_product"])
print("Best matches (cosine similarity):", best_matches["cosine_similarity"])   
print("Best matches (cosine similarity - normalized):", best_matches["cosine_similarity_normalized"])
print("Best matches (L2 distance):", best_matches["l2_distance"])
print("Best matches (L2 distance - normalized):", best_matches["l2_distance_normalized"])


# Step 6: Compare the top-five indices from cosine similarity and L2 distance.
# TODO: Explain whether the rankings match. Normalization affects vector lengths:
#       cosine compares direction, while L2 also reflects distance/magnitude.


'''Output:
Normalized query shape: (128,)
Cosine similarity (normalized) shape: (100000,)
L2 distance (normalized) shape: (100000,)
Best matches (dot product): [55702 60753  7746 29255 56686]
Best matches (cosine similarity): [26271 56090 77681 94425 67070]
Best matches (cosine similarity - normalized): [26271 56090 77681 94425 67070]
Best matches (L2 distance): [77681 67070 74881 94425 93070]
Best matches (L2 distance - normalized): [67070 94425 77681 56090 26271]'''