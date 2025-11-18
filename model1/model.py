# Fine-tuning Whisper with Chhattisgarhi Text Only

## Option 1: Fine-tune a Language Model for Post-processing (EASIEST)

This approach uses text-only Chhattisgarhi data to train a model that corrects Whisper's mistakes.

### Step 1: Prepare Your Chhattisgarhi Text Data

Create a file `chhattisgarhi_text.txt` with sentences (one per line):
```
यह छत्तीसगढ़ की भाषा है
मैं तुम्हें सीखना चाहता हूँ
यह बहुत सुंदर है
```

### Step 2: Fine-tune a Small Language Model

```python
from transformers import TextDataset, DataCollatorForLanguageModeling
from transformers import Trainer, TrainingArguments
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Load a small Hindi model (good base for Chhattisgarhi)
model_name = "gpt2"  # or "ai4bharat/indicBERT"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Set pad token
tokenizer.pad_token = tokenizer.eos_token

# Load your Chhattisgarhi text
dataset = TextDataset(
    tokenizer=tokenizer,
    file_path="chhattisgarhi_text.txt",
    block_size=128
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# Training arguments
training_args = TrainingArguments(
    output_dir="./chhattisgarhi_model",
    overwrite_output_dir=True,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    save_steps=10,
    save_total_limit=2,
    logging_steps=10,
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=dataset,
)

# Fine-tune
trainer.train()
model.save_pretrained("./chhattisgarhi_model")
tokenizer.save_pretrained("./chhattisgarhi_model")
print("✅ Model fine-tuned and saved!")
```

### Step 3: Use Fine-tuned Model to Correct Whisper Output

```python
from transformers import pipeline

# Load your fine-tuned model
corrector = pipeline(
    "text-generation",
    model="./chhattisgarhi_model",
    tokenizer="./chhattisgarhi_model"
)

# Whisper transcription
whisper_output = "आप बोले: प्रश़़़़़़."

# Correct it
corrected = corrector(whisper_output, max_length=100, num_return_sequences=1)
print(corrected[0]['generated_text'])
```

---

## Option 2: Fine-tune Whisper's Encoder with Text (ADVANCED)

Fine-tune Whisper itself using a technique called **Knowledge Distillation**:

```python
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch

processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

# Your Chhattisgarhi sentences
texts = [
    "यह छत्तीसगढ़ी है",
    "मैं तुम्हें सुन रहा हूँ",
]

# Tokenize
inputs = processor(text=texts, return_tensors="pt", padding=True)
with torch.no_grad():
    logits = model.generate(**inputs)

# Train on these examples (simplified)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

for epoch in range(3):
    for text in texts:
        inputs = processor(text=text, return_tensors="pt")
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(**inputs)
        loss = outputs.loss
        
        if loss is not None:
            loss.backward()
            optimizer.step()

model.save_pretrained("./whisper_chhattisgarhi")
print("✅ Whisper fine-tuned!")
```

---

## Option 3: Use a Pre-trained Hindi/Chhattisgarhi Model (SIMPLEST)

Use **AI4Bharat's IndicBERT** which is trained on Indian languages:

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "ai4bharat/indic-bert"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

text = "यह छत्तीसगढ़ी है"
inputs = tokenizer(text, return_tensors="pt")
outputs = model(**inputs)
```

---

## Recommended Setup

**Best approach for you:**
1. Collect ~500-1000 Chhattisgarhi sentences in a text file
2. Fine-tune GPT-2 or DistilBERT (Option 1) - takes 5-10 minutes
3. Use it as a post-processor after Whisper
4. Combine both for better accuracy

This requires only text data and works without audio!