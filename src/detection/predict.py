import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "models/deberta-detector/best_model"
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device)
model.eval()

def predict_ambiguity(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        
    clear_prob = probs[0].item()
    ambiguous_prob = probs[1].item()
    pred_label = "AMBIGUOUS (Muğlak / Eksik)" if ambiguous_prob >= 0.5 else "CLEAR (Net)"
    
    return pred_label, clear_prob, ambiguous_prob

if __name__ == "__main__":
    print("\n--- SocraticQA Belirsizlik Dedektörü Test Modu (Çıkmak için 'q') ---")
    test_samples = [
        "What is the capital of France?",
        "When did the first season come out?",
        "How fast does a jaguar go?",
        "Who wrote Hamlet?"
    ]
    
    print("\nÖrnek Sorgular Deneniyor:")
    for sample in test_samples:
        label, c_p, a_p = predict_ambiguity(sample)
        print(f"Soru: '{sample}'")
        print(f"  -> Karar: {label} (Net: %{c_p*100:.1f} | Muğlak: %{a_p*100:.1f})\n")

    while True:
        query = input("Kendi sorunu gir: ")
        if query.strip().lower() == 'q':
            break
        if not query.strip():
            continue
        label, c_p, a_p = predict_ambiguity(query)
        print(f"  -> Karar: {label} (Net: %{c_p*100:.1f} | Muğlak: %{a_p*100:.1f})\n")
