
import numpy as np
from sentence_transformers import SentenceTransformer

documents = [
    "How do I reset my forgotten password?",
    "Steps to update your account email or profile details.",
    "Why was my credit card charged twice on my monthly invoice?",
    "Troubleshooting login errors and two-factor authentication codes.",
    "How to upgrade, downgrade, or cancel your subscription plan.",
    "Requesting a refund or downloading past billing receipts.",
    "Unlocking an account after too many failed sign-in attempts.",
    "Managing team members and role permissions in your workspace.",
    "Updating your saved payment method before the next billing cycle.",
    "What to do if you are not receiving the password reset email.",
    "How to permanently delete your account and associated data.",
]

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(documents)
embeddings = np.asarray(embeddings, dtype="float32")

print("Embedding matrix shape:", embeddings.shape)

import faiss

dimension = embeddings.shape[1]  # 384
index = faiss.IndexFlatL2(dimension)

# Normalise embeddings in-place before adding to the index
faiss.normalize_L2(embeddings)

# Add all document vectors to the index
index.add(embeddings)

print("Total vectors stored in FAISS index:", index.ntotal)



def search_kb(query: str, k: int = 3):
    query_vec = model.encode([query])
    query_vec = np.asarray(query_vec, dtype="float32")
    faiss.normalize_L2(query_vec)

    distances, indices = index.search(query_vec, k)

    print(f"\nQuery: {query!r}")
    print("Rank | Score | Matched Sentence")
    print("-" * 70)
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        if idx != -1:
            # Since vectors are L2-normalized, squared L2 distance d^2 = 2 - 2*cos_sim
            cosine_sim = 1.0 - (dist / 2.0)
            print(f"{rank}    | {cosine_sim:.4f} | {documents[idx]}")


test_queries = [
    "I forgot my login details and can't sign in",
    "Why was my card billed extra this month?",
    "Can I remove a teammate from our account?",
]

for q in test_queries:
    search_kb(q, k=3)


def run_cli(k: int = 3):
    print("\n=== Knowledge Base Semantic Search CLI ===")
    print("Type a question to search, or type 'exit' to quit.")

    while True:
        try:
            user_query = input("\nSearch> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting search CLI. Goodbye!")
            break

        if not user_query:
            print("Please enter a search query or type 'exit' to quit.")
            continue

        if user_query.lower() in {"exit", "quit"}:
            print("Exiting search CLI. Goodbye!")
            break

        search_kb(user_query, k=k)


if __name__ == "__main__":
    run_cli(k=3)
