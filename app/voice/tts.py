import asyncio
import numpy as np
from piper import PiperVoice
import io
import tempfile
import os
from typing import Optional

class TTSProcessor:
    def __init__(self, model_path: Optional[str] = None):
        """Initialize Piper TTS model"""
        # Use a default model if none provided
        if model_path is None:
            model_path = "models/en_US-lessac-medium.onnx"
        
        try:
            if os.path.exists(model_path):
                self.model = PiperVoice.load(model_path)
                self.use_fallback = False
                print(f"Loaded Piper TTS model: {model_path}")
            else:
                self.model = None
                self.use_fallback = True
                print(f"Piper model not found at {model_path}, using fallback")
        except Exception as e:
            self.model = None
            self.use_fallback = True
            print(f"Failed to load Piper model: {e}, using fallback")
        
        self.sample_rate = 22050  # Piper default
    
    async def synthesize_speech(self, text: str) -> Optional[bytes]:
        """Convert text to speech audio"""
        try:
            if self.use_fallback:
                # Fallback: generate a simple tone pattern for demo
                return self._generate_fallback_audio(text)
            
            # Use Piper TTS - synthesize directly to bytes
            audio_generator = await asyncio.to_thread(
                self.model.synthesize,
                text
            )
            # Convert AudioChunk generator to bytes
            audio_chunks = []
            for chunk in audio_generator:
                # Convert float32 array to int16 bytes
                audio_int16 = (chunk.audio_float_array * 32767).astype(np.int16)
                audio_chunks.append(audio_int16.tobytes())
            pcm_data = b''.join(audio_chunks)
            
            # Add WAV header
            return self._add_wav_header(pcm_data)
                
        except Exception as e:
            print(f"TTS Error: {e}")
            return self._generate_fallback_audio(text)
    
    def _generate_fallback_audio(self, text: str) -> bytes:
        """Generate fallback audio (simple tone pattern) wrapped as WAV"""
        duration = max(0.35, min(len(text) * 0.06, 1.2))  # short "beep" but voice-like length
        t = np.linspace(0, duration, int(self.sample_rate * duration), False)
        frequency = 220 + (len(text) % 120)
        tone = 0.15 * np.sin(2 * np.pi * frequency * t)
        tone += 0.1 * np.sin(2 * np.pi * frequency * 2 * t)
        pcm16 = np.clip(tone * 32767, -32768, 32767).astype(np.int16)

        # Build a minimal WAV header for 16-bit PCM mono
        num_channels = 1
        byte_rate = self.sample_rate * num_channels * 2
        block_align = num_channels * 2
        subchunk2_size = pcm16.nbytes
        chunk_size = 36 + subchunk2_size

        import struct
        header = struct.pack(
            '<4sI4s4sIHHIIHH4sI',
            b'RIFF', chunk_size, b'WAVE', b'fmt ', 16, 1, num_channels,
            self.sample_rate, byte_rate, block_align, 16, b'data', subchunk2_size
        )
        return header + pcm16.tobytes()
    
    def _add_wav_header(self, pcm_data: bytes) -> bytes:
        """Add WAV header to PCM data"""
        num_channels = 1
        byte_rate = self.sample_rate * num_channels * 2
        block_align = num_channels * 2
        subchunk2_size = len(pcm_data)
        chunk_size = 36 + subchunk2_size

        import struct
        header = struct.pack(
            '<4sI4s4sIHHIIHH4sI',
            b'RIFF', chunk_size, b'WAVE', b'fmt ', 16, 1, num_channels,
            self.sample_rate, byte_rate, block_align, 16, b'data', subchunk2_size
        )
        return header + pcm_data

    def get_sample_rate(self) -> int:
        return self.sample_rate
