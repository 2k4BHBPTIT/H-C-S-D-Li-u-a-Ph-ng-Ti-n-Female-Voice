from pymongo import MongoClient
import os

class MongoDBClient:
    def __init__(self, uri="mongodb://localhost:27017/", db_name="voice_retrieval"):
        self.client = MongoClient(uri)
        self.db = self.client[db_name]
        self.collection = self.db["metadata"]

    def insert_metadata(self, faiss_id, filename, filepath, extra_info=None):
        """
        Store metadata mapped to FAISS index ID.
        """
        document = {
            "faiss_id": int(faiss_id),
            "filename": filename,
            "filepath": filepath,
        }
        if extra_info:
            document.update(extra_info)
            
        return self.collection.insert_one(document)

    def get_metadata(self, faiss_id):
        """
        Retrieve metadata by FAISS index ID.
        """
        return self.collection.find_one({"faiss_id": int(faiss_id)})

    def get_all_metadata(self):
        return list(self.collection.find())

if __name__ == "__main__":
    try:
        db = MongoDBClient()
        print("MongoDB Client initialized.")
    except Exception as e:
        print(f"Error connecting to MongoDB: {e}")
