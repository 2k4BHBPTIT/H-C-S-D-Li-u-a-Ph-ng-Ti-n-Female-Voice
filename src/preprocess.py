import librosa
import numpy as np
import torch
import os

class AudioPreprocessor:
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        # Load Silero VAD model
        self.model, self.utils = torch.hub.load(repo_or_dir='snakers4/silero-vad',
                                              model='silero_vad',
                                              force_reload=False)
        (self.get_speech_timestamps, self.save_audio, self.read_audio, self.VADIterator, self.collect_chunks) = self.utils

    def analyze(self, audio_path: str) -> dict:
        """
        Analyze an audio file and return a compact set of quality/debug metrics.
        These metrics are intentionally lightweight so they can be computed quickly
        during upload or indexing.
        """
        wav_np, _ = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        duration_s = float(len(wav_np) / self.sample_rate) if self.sample_rate else 0.0

        peak = float(np.max(np.abs(wav_np))) if wav_np.size else 0.0
        rms = float(np.sqrt(np.mean(np.square(wav_np)))) if wav_np.size else 0.0
        clip_ratio = float(np.mean(np.abs(wav_np) >= 0.99)) if wav_np.size else 0.0

        wav = torch.from_numpy(wav_np).float()
        speech_timestamps = self.get_speech_timestamps(wav, self.model, sampling_rate=self.sample_rate)
        speech_samples = int(sum(max(0, ts["end"] - ts["start"]) for ts in speech_timestamps)) if speech_timestamps else 0
        speech_s = float(speech_samples / self.sample_rate) if self.sample_rate else 0.0
        speech_ratio = float(speech_s / duration_s) if duration_s > 0 else 0.0

        return {
            "sample_rate": int(self.sample_rate),
            "duration_s": duration_s,
            "n_samples": int(wav_np.size),
            "peak": peak,
            "rms": rms,
            "clip_ratio": clip_ratio,
            "vad_segments": int(len(speech_timestamps) if speech_timestamps else 0),
            "speech_s": speech_s,
            "speech_ratio": speech_ratio,
        }

    def normalize_audio(self, audio):
        """Apply peak normalization."""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio

    def remove_silence(self, audio_path):
        """Remove silence using Silero VAD."""
        # Use librosa to load audio instead of torchaudio to avoid torchcodec issues
        wav_np, _ = librosa.load(audio_path, sr=self.sample_rate)
        wav = torch.from_numpy(wav_np).float()
        
        speech_timestamps = self.get_speech_timestamps(wav, self.model, sampling_rate=self.sample_rate)
        
        if not speech_timestamps:
            return None
            
        speech_audio = self.collect_chunks(speech_timestamps, wav)
        return speech_audio.numpy()

    def segment_audio(self, audio, segment_length_s=5):
        """Segment audio into fixed-length chunks."""
        segment_samples = segment_length_s * self.sample_rate
        n_segments = len(audio) // segment_samples
        
        if n_segments == 0:
            return [audio] # Return original if shorter than segment_length
            
        segments = []
        for i in range(n_segments):
            start = i * segment_samples
            end = start + segment_samples
            segments.append(audio[start:end])
        return segments

    def process(self, audio_path, segment=False):
        """Full preprocessing pipeline: VAD + Normalization."""
        # 1. Remove silence
        audio = self.remove_silence(audio_path)
        if audio is None:
            print(f"Warning: No speech detected in {audio_path}")
            return None
            
        # 2. Normalize
        normalized_audio = self.normalize_audio(audio)
        
        if segment:
            return self.segment_audio(normalized_audio)
            
        return [normalized_audio]

if __name__ == "__main__":
    # Test preprocessing
    preprocessor = AudioPreprocessor()
    print("Preprocessor initialized.")
