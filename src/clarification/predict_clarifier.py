import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

BASE_MODEL = "google/flan-t5-base"
ADAPTER_PATH = "models/flan-t5-clarifier/best_lora_adapter"

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device} aktif.")

print("Model ve LoRA adaptörü yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH).to(device)
model.eval()

def generate_clarification(query: str, max_new_tokens: int = 40):
    prompt = f"clarify: {query}"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=2
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

if __name__ == "__main__":
    test_queries = [
        "Tell me about Obama family tree.",
        "How fast does a jaguar go?",
        "When did the first season come out?",
        "I want to buy a computer."
    ]

    print("\n--- Örnek Netleştirme Soruları ---")
    for q in test_queries:
        clarifying_q = generate_clarification(q)
        print(f"Kullanıcı Sorusu: '{q}'")
        print(f"-> Sokratik Soru : '{clarifying_q}'\n")

    while True:
        user_input = input("Test etmek istediğin soruyu gir (çıkmak için 'q'): ")
        if user_input.strip().lower() == "q":
            break
        if not user_input.strip():
            continue
        cq = generate_clarification(user_input)
        print(f"-> Sokratik Soru: {cq}\n")
