import sys
import io
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Fix encoding for Windows console - IMPORTANT
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

model_path = r"nllb_training\nllb_finetuned_final"

print("Loading model...")
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
print(f"[OK] Model loaded on {device}")

# Set language codes
SRC_LANG = "hne_Deva"  # Chhattisgarhi
TGT_LANG = "hin_Deva"  # Hindi

tokenizer.src_lang = SRC_LANG
tokenizer.tgt_lang = TGT_LANG

def translate_chhattisgarhi_to_hindi(text):
    """Translate Chhattisgarhi text to Hindi"""
    
    # Tokenize input
    inputs = tokenizer(text, return_tensors="pt").to(device)
    
    # Get target language token ID
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
    
    # Generate translation
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_length=256,
            num_beams=4,
            early_stopping=True,
        )
    
    # Decode the output
    translation = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    return translation

# Test examples
test_sentences = [
    "का हाल चाल हे",
    "तुंहर नाम का ए",
    "नमस्कार"
]

print("\n" + "="*60)
print("Testing Chhattisgarhi to Hindi Translation")
print("="*60)

for sentence in test_sentences:
    print(f"\nChhattisgarhi: {sentence}")
    try:
        translation = translate_chhattisgarhi_to_hindi(sentence)
        print(f"Hindi: {translation}")
    except Exception as e:
        print(f"Error: {e}")
    print("-"*60)

# Interactive mode
print("\n" + "="*60)
print("Interactive Translation Mode")
print("="*60)
print("Type 'quit' to exit\n")

while True:
    try:
        user_input = input("Enter Chhattisgarhi text: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Exiting...")
            break
        
        if not user_input:
            print("Please enter some text!")
            continue
        
        translation = translate_chhattisgarhi_to_hindi(user_input)
        print(f"Hindi translation: {translation}\n")
    
    except KeyboardInterrupt:
        print("\nExiting...")
        break
    except Exception as e:
        print(f"Error: {e}\n")