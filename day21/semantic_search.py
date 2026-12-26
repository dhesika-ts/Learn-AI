from sentence_transformers import SentenceTransformer
from sentence_transformers import util
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

incidents=[
"Application is working correctly.",
"Dashboard loads successfully without errors.",
"User can log in and access the home page.",
"Reports are generated and downloaded successfully.",
"Search results are displayed as expected.",
"Profile details are saved successfully.",
"The application is responding normally.",
"API request completed successfully with status 200.",
"Data is syncing correctly between services.",
"No issues observed during the latest test.",
"Application crashed during login.",
"API is returning internal server errors.",
"Dashboard remains blank after loading.",
"Users cannot reset their passwords.",
"Application freezes when opening the reports page.",
"File upload fails with an unexpected error.",
"Search functionality returns no results for valid queries.",
]

model=SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

embeddings=model.encode(
    incidents,
    convert_to_tensor=True,
    normalize_embeddings=True
)

print(embeddings.shape)

query="Data is not loading in application"

query_embedding=model.encode(
    query,
    convert_to_tensor=True,
    normalize_embeddings=True
)

scores=util.cos_sim(
    query_embedding,embeddings
)[0]

top_results=scores.topk(
    k=min(5,len(incidents))
)


print("Semantic Search results: ")

for score,idx in zip(top_results.values,top_results.indices):
    print(f"{score.item():.3f}",incidents[idx.item()])

#with keyword search
vectorizer=TfidfVectorizer()

tfdif_matrix=vectorizer.fit_transform(incidents)
query_vector=vectorizer.transform([query])

keyword_score=cosine_similarity(
    query_vector,
    tfdif_matrix
)[0]

top_indices=keyword_score.argsort()[-5:][::-1]

print("Key word search results: ")

for idx in top_indices:
    print(f"{keyword_score[idx]:.3f}",incidents[idx])