import sys
from unittest.mock import MagicMock

# Mock k2 to avoid optional dependency issues on Windows/Python 3.13
if "k2" not in sys.modules:
    sys.modules["k2"] = MagicMock()

import torch
import numpy as np

class SpeakerEncoder:
    def __init__(self, model_source="speechbrain/spkrec-ecapa-voxceleb", device=None):
        # Import SpeechBrain lazily to avoid optional-integration import issues
        # on some Windows/Python versions during unrelated library imports.
        from speechbrain.inference.speaker import EncoderClassifier

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        print(f"Loading ECAPA-TDNN model on {self.device}...")
        self.classifier = EncoderClassifier.from_hparams(source=model_source, run_opts={"device": self.device})

    def extract_embedding(self, audio_signal):
        """
        Extract 192D speaker embedding from audio signal.
        audio_signal: numpy array of the audio signal (preprocessed)
        """
        # Convert numpy to torch tensor
        if isinstance(audio_signal, np.ndarray):
            audio_signal = torch.from_numpy(audio_signal).float()
        
        # Ensure signal is 2D (batch, time)
        if audio_signal.dim() == 1:
            audio_signal = audio_signal.unsqueeze(0)
            
        audio_signal = audio_signal.to(self.device)
        
        with torch.no_grad():
            embeddings = self.classifier.encode_batch(audio_signal)
            # ECAPA-TDNN returns (batch, 1, 192)
            embeddings = embeddings.squeeze(1).cpu().numpy()
            
        # Normalize the embedding to unit length (for cosine similarity)
        norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norm + 1e-6)
        
        return embeddings[0]

if __name__ == "__main__":
    encoder = SpeakerEncoder()
    print("Speaker Encoder initialized.")
    # Test with dummy data
    dummy_audio = np.random.randn(16000 * 5) # 5 seconds of noise
    emb = encoder.extract_embedding(dummy_audio)
    print(f"Embedding shape: {emb.shape}")
