"""Do sentences with a close meaning get close vectors? Run with: python -m checks.check_embeddings"""
import numpy as np

from app.core.embeddings import get_embeddings

question = "How do I get my money back?"
sentences = ["The refund is started the same day.", "The courier collects the parcel.", "Pune is a city in India."]

q, *vectors = get_embeddings().embed_documents([question, *sentences])
print("Numbers in one vector:", len(q))
for sentence, v in zip(sentences, vectors):
    score = np.dot(q, v) / (np.linalg.norm(q) * np.linalg.norm(v))
    print(f"{score:.2f}  {sentence}")
