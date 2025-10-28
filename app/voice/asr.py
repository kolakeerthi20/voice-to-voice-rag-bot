import asyncio
import numpy as np
from faster_whisper import WhisperModel
from typing import Optional
import io
import soundfile as sf

class ASRProcessor:
    def __init__(self, model_size: str = "base"):
        """Initialize Whisper ASR model"""
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        self.sample_rate = 16000
    
    async def transcribe_audio(self, audio_data: bytes) -> Optional[str]:
        """Transcribe audio bytes to text"""
        try:
            # Convert bytes to numpy array
            audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            
            # First pass: fast decode without VAD filter (short utterances can be dropped by VAD)
            segments, info = await asyncio.to_thread(
                self.model.transcribe,
                audio_array,
                language="en",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False
            )
            
            # Combine all segments
            text = " ".join([segment.text.strip() for segment in segments])
            if text.strip():
                return text.strip()

            # Fallback: enable VAD and relax decoding
            segments, info = await asyncio.to_thread(
                self.model.transcribe,
                audio_array,
                language="en",
                beam_size=3,
                best_of=3,
                temperature=0.2,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=300)
            )
            text = " ".join([segment.text.strip() for segment in segments])
            return text.strip() if text else None
            
        except Exception as e:
            print(f"ASR Error: {e}")
            return None
    
    def is_audio_valid(self, audio_data: bytes, min_duration_ms: int = 1000) -> bool:
        """Check if audio data is valid and long enough"""
        if len(audio_data) < 1000:  # Very short audio
            return False
        
        duration_ms = (len(audio_data) / 2) / self.sample_rate * 1000  # 16-bit = 2 bytes per sample
        return duration_ms >= min_duration_ms
