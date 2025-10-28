import asyncio
import json
import webrtcvad
import numpy as np
from typing import Optional
from app.voice.asr import ASRProcessor
from app.voice.tts import TTSProcessor
from app.rag.pipeline import get_rag_answer_streaming

class VoiceSession:
    def __init__(self, ws):
        self.ws = ws
        self.vad = webrtcvad.Vad(3)  # More aggressive to avoid false positives
        self.buffer = bytearray()
        self.sample_rate = 16000
        self.frame_ms = 20
        self.min_voice_ms = 250
        self.max_voice_ms = 10000  # 10 seconds max
        # Cooldown window to avoid capturing our own TTS
        self.cooldown_until_s: float = 0.0
        # Initialize ASR and TTS
        self.asr = ASRProcessor()
        self.tts = TTSProcessor()
        
        # State tracking
        self.is_listening = False
        self.voice_start_time = None
        
    async def run(self):
        """Main voice session loop"""
        await self.ws.send_text(json.dumps({"type": "ready", "sample_rate": self.sample_rate}))
        
        try:
            while True:
                try:
                    # Receive either text control messages or audio bytes
                    msg = await asyncio.wait_for(self.ws.receive(), timeout=1.0)
                    if msg.get('type') == 'websocket.receive':
                        if 'text' in msg and msg['text']:
                            try:
                                data = json.loads(msg['text'])
                                if data.get('type') == 'barge':
                                    # Cancel cooldown and accept new audio immediately
                                    self.cooldown_until_s = 0.0
                                    self.buffer.clear()
                                    self.is_listening = True
                                    self.voice_start_time = asyncio.get_event_loop().time()
                                    await self.ws.send_text(json.dumps({"type": "listening"}))
                            except Exception:
                                pass
                            continue
                        if 'bytes' in msg and msg['bytes']:
                            # If we're within TTS cooldown, ignore incoming mic frames
                            if asyncio.get_event_loop().time() < self.cooldown_until_s:
                                self.buffer.clear()
                                continue
                            self.buffer.extend(msg['bytes'])
                    
                    # Check for voice activity
                    if self._detect_voice_activity():
                        if not self.is_listening:
                            self.is_listening = True
                            self.voice_start_time = asyncio.get_event_loop().time()
                            await self.ws.send_text(json.dumps({"type": "listening"}))
                    
                    # Check if we should process the utterance
                    if self._should_process_utterance():
                        await self._process_utterance()
                        
                except asyncio.TimeoutError:
                    # Check for timeout conditions
                    if self.is_listening and self._should_timeout():
                        await self._process_utterance()
                except Exception as e:
                    print(f"Voice session error: {e}")
                    break
                    
        except Exception as e:
            print(f"Voice session ended: {e}")
        finally:
            await self.close()
    
    def _detect_voice_activity(self) -> bool:
        """Detect if there's voice activity in the current buffer"""
        frame_len = int(self.sample_rate * (self.frame_ms / 1000)) * 2  # 16-bit = 2 bytes per sample
        if len(self.buffer) < frame_len:
            return False
        
        # Check the last few frames for voice activity
        frames_to_check = min(10, len(self.buffer) // frame_len)
        voice_frames = 0
        
        for i in range(frames_to_check):
            start_idx = len(self.buffer) - (i + 1) * frame_len
            end_idx = start_idx + frame_len
            frame = self.buffer[start_idx:end_idx]
            
            if len(frame) == frame_len:
                try:
                    if self.vad.is_speech(bytes(frame), self.sample_rate):
                        voice_frames += 1
                except:
                    pass
        
        return voice_frames >= 3  # require at least 3 voiced frames to trigger
    
    def _should_process_utterance(self) -> bool:
        """Check if we should process the current utterance"""
        if not self.is_listening:
            return False
        
        # Check if we have enough voice data
        voice_duration_ms = self._get_voice_duration_ms()
        if voice_duration_ms < self.min_voice_ms:
            return False
        
        # Check if voice has stopped (no activity in recent frames)
        if not self._detect_voice_activity():
            return True
        
        # Check if we've hit the maximum duration
        if voice_duration_ms >= self.max_voice_ms:
            return True
        
        return False
    
    def _should_timeout(self) -> bool:
        """Check if we should timeout the current listening session"""
        if not self.is_listening:
            return False
        
        voice_duration_ms = self._get_voice_duration_ms()
        return voice_duration_ms >= self.max_voice_ms
    
    def _get_voice_duration_ms(self) -> float:
        """Get the duration of the current voice session in milliseconds"""
        if not self.is_listening or self.voice_start_time is None:
            return 0
        
        elapsed = asyncio.get_event_loop().time() - self.voice_start_time
        return elapsed * 1000
    
    async def _process_utterance(self):
        """Process the current utterance: ASR -> RAG -> TTS"""
        try:
            # Reset listening state
            self.is_listening = False
            self.voice_start_time = None
            
            # Convert buffer to audio data
            audio_data = bytes(self.buffer)
            self.buffer.clear()
            
            # Check if audio is valid
            if not self.asr.is_audio_valid(audio_data):
                await self.ws.send_text(json.dumps({"type": "error", "message": "Audio too short"}))
                return
            
            # Send processing status
            await self.ws.send_text(json.dumps({"type": "processing"}))
            
            # ASR: Convert speech to text
            text = await self.asr.transcribe_audio(audio_data)
            # Drop short/echo artefacts when within recent cooldown
            if not text:
                await self.ws.send_text(json.dumps({"type": "error", "message": "Could not transcribe audio"}))
                return
            recent_cooldown = (asyncio.get_event_loop().time() - self.cooldown_until_s) <= 1.5
            normalized = text.strip().lower()
            trivial = {"ok", "okay", "oh", "hmm", "uh", "thanks", "thank you"}
            if recent_cooldown and (normalized in trivial or len(normalized.split()) <= 2):
                # Ignore likely echo of our own speech
                return
            
            # Send transcribed text
            await self.ws.send_text(json.dumps({"type": "transcript", "text": text}))
            
            # RAG: Get answer
            answer = await get_rag_answer_streaming(text)
            await self.ws.send_text(json.dumps({"type": "answer", "text": answer}))
            
            # TTS: Convert answer to speech
            audio_response = await self.tts.synthesize_speech(answer)
            if audio_response:
                print(f"Sending audio response: {len(audio_response)} bytes")
                # Notify client to pause mic capture to avoid echo
                await self.ws.send_text(json.dumps({"type": "speaking"}))
                # Set cooldown slightly beyond playback start
                self.cooldown_until_s = asyncio.get_event_loop().time() + 1.0
                await self.ws.send_bytes(audio_response)
                await self.ws.send_text(json.dumps({"type": "audio_complete"}))
            else:
                print("TTS returned empty audio")
                await self.ws.send_text(json.dumps({"type": "error", "message": "Could not generate speech"}))
                
        except Exception as e:
            print(f"Error processing utterance: {e}")
            await self.ws.send_text(json.dumps({"type": "error", "message": str(e)}))
    
    async def close(self):
        """Close the voice session"""
        try:
            await self.ws.close()
        except:
            pass


