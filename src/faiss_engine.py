import faiss
import numpy as np
import os

class FAISSEngine:
    def __init__(self, dimension=192, index_path="index/speaker_index.index"):
        self.dimension = dimension
        self.index_path = index_path
        self.index = None
        
        if os.path.exists(self.index_path):
            print(f"Loading existing FAISS index from {self.index_path}")
            self.index = faiss.read_index(self.index_path)
        else:
            print("Creating new FAISS IndexFlatIP...")
            # IndexFlatIP uses Inner Product, which is equivalent to Cosine Similarity for normalized vectors
            self.index = faiss.IndexFlatIP(self.dimension)

    def add_embeddings(self, embeddings):
        """
        Add embeddings to the index.
        embeddings: numpy array of shape (n, dimension)
        """
        if not isinstance(embeddings, np.ndarray):
            embeddings = np.array(embeddings).astype('float32')
        
        if len(embeddings.shape) == 1:
            embeddings = embeddings.reshape(1, -1)
            
        self.index.add(embeddings)
        self.save_index()

    def search(self, query_embedding, top_k=5):
        """
        Search for the top_k nearest neighbors.
        query_embedding: numpy array of shape (dimension,) or (1, dimension)
        """
        if not isinstance(query_embedding, np.ndarray):
            query_embedding = np.array(query_embedding).astype('float32')
            
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
            
        distances, indices = self.index.search(query_embedding, top_k)
        return distances[0], indices[0]

    def save_index(self):
        """Save the index to disk."""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        print(f"Index saved to {self.index_path}")

    def get_total_count(self):
        return self.index.ntotal

if __name__ == "__main__":
    engine = FAISSEngine()
    print(f"FAISS Engine initialized. Current total items: {engine.get_total_count()}")
