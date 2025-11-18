def is_speech(audio):
    if len(audio) < 480:
        return False
    
    rms = get_rms(audio)
    if rms < SILENCE_THRESHOLD:
        return False
    
    pcm16 = np.int16(audio * 32767)
    frame_size = 480
    speech_frames = 0
    total_frames = 0
    
    for i in range(0, len(pcm16) - frame_size, frame_size):
        frame = pcm16[i:i + frame_size]
        if len(frame) == frame_size:
            total_frames += 1
            try:
                if vad.is_speech(frame.tobytes(), SAMPLE_RATE):
                    speech_frames += 1
            except:
                pass
    
    return total_frames > 0 and (speech_frames / total_frames) > 0.3

def preprocess_audio(audio):
    """Enhance audio quality for better transcription"""
    # Ensure float32 type
    audio = audio.astype(np.float32)
    
    # Normalize audio
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
    
    # Apply high-pass filter to reduce low-frequency noise
    sos = signal.butter(5, 80, 'hp', fs=SAMPLE_RATE, output='sos')
    audio = signal.sosfilt(sos, audio)
    
    # Normalize again after filtering and convert back to float32
    audio = audio.astype(np.float32)
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
    
    return audio
import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import webrtcvad
import queue, threading, time
import torch
from scipy import signal

# Audio settings
SAMPLE_RATE = 16000
BLOCK_SIZE = 1600
CHUNK_DURATION = 3.0
OVERLAP = 1.0
SILENCE_THRESHOLD = 0.01
MIN_SPEECH_DURATION = 0.5

# VAD settings
vad = webrtcvad.Vad(1)

# GPU Check
device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"
print(f"🚀 डिवाइस: {device.upper()}")
print(f"🔢 कंप्यूट प्रकार: {compute_type}")

# Load Whisper for Chhattisgarhi
model = WhisperModel(
    "small",  # Changed from "turbo" to "small" for better accuracy
    device=device,
    compute_type=compute_type,
    num_workers=4,
    cpu_threads=4
)

print(f"\n📥 मॉडल लोड किया जा रहा है...")

# Audio processing
audio_queue = queue.Queue()
audio_buffer = np.zeros((0,), dtype=np.float32)
running = True
last_speech_time = time.time()

def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"⚠️ {status}")
    audio_queue.put(indata.copy())

def get_rms(audio):
    return np.sqrt(np.mean(audio**2))

def is_speech(audio):
    if len(audio) < 480:
        return False
    
    rms = get_rms(audio)
    if rms < SILENCE_THRESHOLD:
        return False
    
    pcm16 = np.int16(audio * 32767)
    frame_size = 480
    speech_frames = 0
    total_frames = 0
    
    for i in range(0, len(pcm16) - frame_size, frame_size):
        frame = pcm16[i:i + frame_size]
        if len(frame) == frame_size:
            total_frames += 1
            try:
                if vad.is_speech(frame.tobytes(), SAMPLE_RATE):
                    speech_frames += 1
            except:
                pass
    
    return total_frames > 0 and (speech_frames / total_frames) > 0.3

def transcribe_audio():
    global audio_buffer, last_speech_time
    print("🎧 सुन रहे हैं... (Ctrl+C दबाकर रोकें)\n")
    
    while running:
        if not audio_queue.empty():
            chunk = audio_queue.get()
            audio_buffer = np.concatenate((audio_buffer, chunk[:, 0]))
            
            if len(audio_buffer) >= SAMPLE_RATE * CHUNK_DURATION:
                temp_audio = np.copy(audio_buffer)
                overlap_samples = int(SAMPLE_RATE * OVERLAP)
                audio_buffer = audio_buffer[-overlap_samples:]
                
                if not is_speech(temp_audio):
                    continue
                
                if (len(temp_audio) / SAMPLE_RATE) < MIN_SPEECH_DURATION:
                    continue
                
                # Preprocess audio for better accuracy
                temp_audio = preprocess_audio(temp_audio)
                
                try:
                    segments, info = model.transcribe(
                        temp_audio,
                        beam_size=10,  # Increased from 5 to 10 for better accuracy
                        language="hi",  # Fixed to Hindi for Chhattisgarhi
                        vad_filter=True,
                        vad_parameters=dict(
                            threshold=0.5,
                            min_speech_duration_ms=250,
                            min_silence_duration_ms=500
                        ),
                        condition_on_previous_text=True,
                        temperature=0.0,
                        compression_ratio_threshold=2.4,
                        log_prob_threshold=-1.0,
                        no_speech_threshold=0.6
                    )
                    
                    for seg in segments:
                        text = seg.text.strip()
                        if not text:
                            continue
                        
                        print(f"🗣️  आप बोले: {text}")
                        print()
                        
                        last_speech_time = time.time()
                        
                except Exception as e:
                    print(f"❌ त्रुटि: {e}")
        else:
            time.sleep(0.01)

# Start audio stream
stream = sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=1,
    blocksize=BLOCK_SIZE,
    dtype='float32',
    callback=audio_callback
)

thread = threading.Thread(target=transcribe_audio, daemon=True)
thread.start()

with stream:
    try:
        print("✅ तैयार है! बोलना शुरू करें...\n")
        print(f"🎯 भाषा: छत्तीसगढ़ी (हिंदी लिपि में)\n")
        
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n🛑 रुक रहे हैं...")
        running = False
        thread.join(timeout=2)
        print("👋 अलविदा!")