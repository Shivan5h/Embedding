from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('intfloat/e5-small-v2')
documents = [
    "Artificial intelligence is transforming the way we interact with technology in our daily lives.",
    "Machine learning algorithms require large datasets to train and improve their accuracy over time.",
    "Natural language processing enables computers to understand and generate human language.",
    "Deep learning neural networks consist of multiple layers that process information hierarchically.",
    "Computer vision applications can identify objects and patterns in images and videos."
]

doc_embeddings = model.encode(
    [f"passage: {doc}" for doc in documents],
    normalize_embeddings=True
)


def similarity_search(query, top_k=3):
    query_embedding = model.encode(
        f"query: {query}",
        normalize_embeddings=True
    )

    similarities = np.dot(doc_embeddings, query_embedding)
    top_indices = np.argsort(similarities)[::-1][:top_k]
    results = [(documents[idx], similarities[idx]) for idx in top_indices]
    return results

queries = [
    "How do computers understand language?",
    "What is AI and how does it work?",
    "Training models with data"
]

for query in queries:
    print(f"\nQuery: '{query}'")
    results = similarity_search(query, top_k=3)
    
    for rank, (doc, score) in enumerate(results, 1):
        print(f"\n  Rank {rank} (Similarity: {score:.4f}):")
        print(f"  {doc}")
    print()
