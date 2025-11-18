import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

import sys
import io
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import webrtcvad
import queue
import threading
import time
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Fix encoding for Windows console
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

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

print(f"Device: {device.upper()}")
print(f"Compute type: {compute_type}")

# Load Whisper Model for Speech Recognition
print(f"\nLoading Whisper model...")
whisper_model = WhisperModel(
    "small",
    device=device,
    compute_type=compute_type,
    num_workers=4,
    cpu_threads=4
)
print("Whisper model loaded!")

# Load Translation Model
model_path = r"nllb_training\nllb_finetuned_final"
print("\nLoading Translation model...")
translation_model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)
translation_model = translation_model.to(device)
print(f"Translation model loaded on {device}!")

# Set language codes
SRC_LANG = "hne_Deva"  # Chhattisgarhi
TGT_LANG = "hin_Deva"  # Hindi

tokenizer.src_lang = SRC_LANG
tokenizer.tgt_lang = TGT_LANG

# Audio processing variables
audio_queue = queue.Queue()
audio_buffer = np.zeros((0,), dtype=np.float32)
running = True
last_speech_time = time.time()

def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"Warning: {status}")
    audio_queue.put(indata.copy())

def get_rms(audio):
    return np.sqrt(np.mean(audio**2))

def preprocess_audio(audio):
    """Simple audio normalization without filters"""
    audio = audio.astype(np.float32)
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.95
    return audio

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

def translate_chhattisgarhi_to_hindi(text):
    """Translate Chhattisgarhi text to Hindi"""
    try:
        # Tokenize input
        inputs = tokenizer(text, return_tensors="pt").to(device)
        
        # Get target language token ID
        forced_bos_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
        
        # Generate translation
        with torch.no_grad():
            outputs = translation_model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                max_length=256,
                num_beams=4,
                early_stopping=True,
            )
        
        # Decode the output
        translation = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        return translation
    except Exception as e:
        print(f"❌ Translation Error: {e}")
        return None

def transcribe_and_translate():
    global audio_buffer, last_speech_time
    print("Listening...\n")
    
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
                
                # Preprocess audio
                temp_audio = preprocess_audio(temp_audio)
                
                try:
                    # Transcribe audio to text
                    segments, info = whisper_model.transcribe(
                        temp_audio,
                        beam_size=10,
                        language="hi",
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
                        
                        print(f"Chhattisgarhi: {text}")
                        
                        # Translate to Hindi
                        translation = translate_chhattisgarhi_to_hindi(text)
                        if translation:
                            print(f"Hindi: {translation}")
                        print("-"*60)
                        
                        last_speech_time = time.time()
                        
                except Exception as e:
                    print(f"Error: {e}")
        else:
            time.sleep(0.01)

# Main execution
if __name__ == "__main__":
    print("\n" + "="*60)
    print("Chhattisgarhi to Hindi - Audio Translation System")
    print("="*60 + "\n")
    
    # Start audio stream
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        blocksize=BLOCK_SIZE,
        dtype='float32',
        callback=audio_callback
    )
    
    thread = threading.Thread(target=transcribe_and_translate, daemon=True)
    thread.start()
    
    with stream:
        try:
            print("Ready! Start speaking...\n")
            print("Language: Chhattisgarhi -> Hindi\n")
            
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nStopping...")
            running = False
            thread.join(timeout=2)
            print("Goodbye!")