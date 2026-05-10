import sys
from unittest.mock import MagicMock

# Mock k2 to avoid optional dependency issues on Windows/Python 3.13
sys.modules["k2"] = MagicMock()

import os
import argparse
from preprocess import AudioPreprocessor
from embedding_model import SpeakerEncoder
from faiss_engine import FAISSEngine
from database import MongoDBClient
import numpy as np

class VoiceRetrievalSystem:
    def __init__(self):
        self.preprocessor = AudioPreprocessor()
        # Lazily initialize the encoder after the first audio load.
        # This avoids edge-case import interactions on some Windows/Python versions.
        self.encoder = None
        self.faiss_engine = FAISSEngine()
        try:
            self.db = MongoDBClient()
        except Exception as e:
            print(f"Warning: MongoDB not available. Meta-data will not be saved/retrieved. Error: {e}")
            self.db = None

    def _ensure_encoder(self):
        if self.encoder is None:
            self.encoder = SpeakerEncoder()

    def index_directory(self, directory_path):
        """Index all audio files in a directory."""
        audio_files = [f for f in os.listdir(directory_path) if f.endswith(('.wav', '.mp3', '.flac'))]
        print(f"Found {len(audio_files)} audio files in {directory_path}")

        for filename in audio_files:
            filepath = os.path.join(directory_path, filename)
            print(f"Processing {filename}...")

            analysis = None
            try:
                analysis = self.preprocessor.analyze(filepath)
            except Exception as e:
                print(f"Warning: analysis failed for {filename}. Error: {e}")
            
            # 1. Preprocess (VAD + Normalization)
            processed_segments = self.preprocessor.process(filepath, segment=True)
            if not processed_segments:
                continue

            self._ensure_encoder()
                
            for i, segment_audio in enumerate(processed_segments):
                # 2. Extract Embedding (ECAPA-TDNN)
                embedding = self.encoder.extract_embedding(segment_audio)
                
                # 3. Add to FAISS
                current_id = self.faiss_engine.get_total_count()
                self.faiss_engine.add_embeddings(embedding)
                
                # 4. Save to MongoDB
                if self.db:
                    self.db.insert_metadata(
                        current_id, 
                        filename, 
                        filepath, 
                        extra_info={"segment_id": i, "analysis": analysis} if analysis else {"segment_id": i}
                    )
                
        print("Indexing complete.")

    def search_voice(self, audio_path, top_k=5):
        """Search for similar voices."""
        print(f"Searching for similar voices to {audio_path}...")

        analysis = None
        try:
            analysis = self.preprocessor.analyze(audio_path)
            print(f"Analysis: duration={analysis.get('duration_s'):.2f}s speech_ratio={analysis.get('speech_ratio'):.2f}")
        except Exception as e:
            print(f"Warning: analysis failed. Error: {e}")
        
        # 1. Preprocess
        processed_segments = self.preprocessor.process(audio_path, segment=False)
        if not processed_segments:
            return []

        self._ensure_encoder()
        
        # Use the first segment (or whole audio if segment=False) for search
        query_audio = processed_segments[0]
            
        # 2. Extract Embedding
        query_embedding = self.encoder.extract_embedding(query_audio)
        
        # 3. FAISS Search
        distances, indices = self.faiss_engine.search(query_embedding, top_k=top_k)
        
        # 4. Retrieve Metadata
        results = []
        for dist, idx in zip(distances, indices):
            if idx == -1: continue
            
            metadata = self.db.get_metadata(idx) if self.db else None
            results.append({
                "score": float(dist),
                "id": int(idx),
                "metadata": metadata if metadata else {"filename": f"Unknown (ID: {idx})"},
                "query_analysis": analysis,
            })
            
        return results

def main():
    parser = argparse.ArgumentParser(description="Advanced Female Voice Retrieval System")
    parser.add_argument("--mode", choices=["index", "search"], required=True, help="Mode: index or search")
    parser.add_argument("--path", required=True, help="Path to audio file (for search) or directory (for index)")
    parser.add_argument("--top_k", type=int, default=5, help="Number of results to return")
    
    args = parser.parse_args()
    
    system = VoiceRetrievalSystem()
    
    if args.mode == "index":
        system.index_directory(args.path)
    elif args.mode == "search":
        results = system.search_voice(args.path, top_k=args.top_k)
        print("\nSearch Results:")
        for i, res in enumerate(results):
            print(f"{i+1}. Score: {res['score']:.4f} | File: {res['metadata'].get('filename')}")

if __name__ == "__main__":
    main()
