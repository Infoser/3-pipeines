from transformers import AutoTokenizer, AutoModelForTextToWaveform
import sounddevice as sd
import soundfile as sf
import torch
import time

tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-hin")
model = AutoModelForTextToWaveform.from_pretrained("facebook/mms-tts-hin")

def play_wav_array(arr, sr=16000):
    sd.play(arr, sr)
    sd.wait()

def tts_stream(text):
    # Split into streaming chunks
    chunks = text.replace("।", "|").split("|")
    chunks = [c.strip() for c in chunks if c.strip()]

    for part in chunks:
        print("Speaking:", part)

        inputs = tokenizer(part, return_tensors="pt")

        with torch.no_grad():
            waveform = model(**inputs).waveform
        
        audio = waveform.squeeze().cpu().numpy()

        # Play instantly (streaming effect)
        play_wav_array(audio)
        time.sleep(0.1)

# Test
tts_stream("मेरा नाम अमन है। मैं रायपुर से हूँ। आप कैसे हो?")