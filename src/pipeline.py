import torch
import re
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    AutoModelForSeq2SeqLM, 
    AutoModelForCausalLM
)
from peft import PeftModel

DETECTOR_PATH = "models/deberta-detector/best_model"
CLARIFIER_BASE = "google/flan-t5-base"
CLARIFIER_ADAPTER = "models/flan-t5-clarifier/best_lora_adapter"
GENERATOR_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

class SocraticPipeline:
    def __init__(self, device=None, ambiguity_threshold=0.60):
        if device is None:
            self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        print(f"[Pipeline] Aktif Cihaz: {self.device}")
        self.threshold = ambiguity_threshold
        
        self._load_detector()
        self._load_clarifier()
        self._load_generator()
        
        self.max_clarification_turns = 2
        self.session_turns = 0
        self.context_history = []

    def _load_detector(self):
        print("[Pipeline] 1/3 Belirsizlik Dedektörü yükleniyor...")
        self.det_tokenizer = AutoTokenizer.from_pretrained(DETECTOR_PATH)
        self.det_model = AutoModelForSequenceClassification.from_pretrained(DETECTOR_PATH).to(self.device)
        self.det_model.eval()

    def _load_clarifier(self):
        print("[Pipeline] 2/3 Sokratik Soru Üretici (FLAN-T5 + LoRA) yükleniyor...")
        self.cla_tokenizer = AutoTokenizer.from_pretrained(CLARIFIER_BASE)
        base_model = AutoModelForSeq2SeqLM.from_pretrained(CLARIFIER_BASE)
        self.cla_model = PeftModel.from_pretrained(base_model, CLARIFIER_ADAPTER).to(self.device)
        self.cla_model.eval()

    def _load_generator(self):
        print("[Pipeline] 3/3 Nihai Yanıt Üretici (SmolLM2-1.7B-Instruct) yükleniyor...")
        self.gen_tokenizer = AutoTokenizer.from_pretrained(GENERATOR_MODEL)
        self.gen_model = AutoModelForCausalLM.from_pretrained(
            GENERATOR_MODEL,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True
        ).to(self.device)
        self.gen_model.eval()

    def detect_ambiguity(self, text: str):
        inputs = self.det_tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(self.device)
        with torch.no_grad():
            logits = self.det_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
        
        ambiguous_prob = probs[1].item()
        is_ambiguous = ambiguous_prob >= self.threshold
        return is_ambiguous, ambiguous_prob

    def generate_clarification_question(self, query: str):
        prompt = f"clarify: {query}"
        inputs = self.cla_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(self.device)
        with torch.no_grad():
            outputs = self.cla_model.generate(
                **inputs,
                max_new_tokens=40,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=2
            )
        return self.cla_tokenizer.decode(outputs[0], skip_special_tokens=True)

    def extract_disambiguation_options(self, query: str):
        """Muğlak varlıkları iki net buton seçeneğine ayrıştırır."""
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an entity disambiguation assistant. For an ambiguous user question, "
                    "output strictly TWO distinct possible entity meanings separated by a comma. "
                    "Do not include dates, verbs, or full sentences. Output only the two labels.\n"
                    "Examples:\n"
                    "Query: How fast does a jaguar go? -> Jaguar Car, Wild Animal\n"
                    "Query: When did Jordan retire? -> Michael Jordan (Athlete), Jordan (Country)\n"
                    "Query: When was Apple founded? -> Apple Inc. (Tech), Apple Corps (Records)\n"
                    "Query: Tell me about Mercury. -> Mercury Planet, Chemical Element"
                )
            },
            {"role": "user", "content": f"Query: {query} ->"}
        ]
        prompt = self.gen_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.gen_tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.gen_model.generate(
                **inputs,
                max_new_tokens=30,
                temperature=0.1,
                top_p=0.8,
                do_sample=False,
                pad_token_id=self.gen_tokenizer.eos_token_id
            )

        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        raw_text = self.gen_tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        
        parts = [p.strip().strip('"\'.-') for p in raw_text.split(",") if p.strip()]
        unique_options = []
        for p in parts:
            clean = re.sub(r'[{}\[\]"\'\:\n]', '', p).strip()
            if clean and not clean.isdigit() and len(clean) > 2:
                if clean.lower() not in [u.lower() for u in unique_options]:
                    unique_options.append(clean)

        if len(unique_options) < 2:
            return ["Option 1", "Option 2"]
        return unique_options[:2]

    def generate_final_answer(self, user_query: str):
        if len(self.context_history) >= 2:
            initial_query = self.context_history[0].replace("User: ", "")
            fused_instruction = (
                f"Question: {initial_query}\n"
                f"Clarification: {user_query}\n"
                f"Answer the initial question concisely and factually based strictly on this clarification."
            )
            messages = [
                {"role": "system", "content": "You are a concise, factual encyclopedia assistant. Answer clearly."},
                {"role": "user", "content": fused_instruction}
            ]
        else:
            messages = [
                {"role": "system", "content": "You are a concise, factual encyclopedia assistant. Answer clearly."},
                {"role": "user", "content": user_query}
            ]

        prompt = self.gen_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.gen_tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.gen_model.generate(
                **inputs,
                max_new_tokens=140,
                temperature=0.2,
                top_p=0.9,
                repetition_penalty=1.12,
                do_sample=True
            )
        
        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return self.gen_tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    def reset_session(self):
        self.session_turns = 0
        self.context_history = []

    def process_query(self, user_query: str, custom_threshold: float = None):
        if custom_threshold is not None:
            self.threshold = custom_threshold

        if self.session_turns > 0:
            self.context_history.append(f"User: {user_query}")
            answer = self.generate_final_answer(user_query)
            self.reset_session()
            return {
                "action": "ANSWER",
                "ambiguity_score": None,
                "options": [],
                "message": answer
            }

        is_ambiguous, ambiguity_score = self.detect_ambiguity(user_query)

        if is_ambiguous and self.session_turns < self.max_clarification_turns:
            self.session_turns += 1
            self.context_history.append(f"User: {user_query}")
            clarifying_question = self.generate_clarification_question(user_query)
            options = self.extract_disambiguation_options(user_query)
            self.context_history.append(f"Agent: {clarifying_question}")
            
            return {
                "action": "CLARIFY",
                "ambiguity_score": round(ambiguity_score, 4),
                "options": options,
                "clarification_turn": self.session_turns,
                "message": clarifying_question
            }
        else:
            self.context_history.append(f"User: {user_query}")
            answer = self.generate_final_answer(user_query)
            self.reset_session()
            return {
                "action": "ANSWER",
                "ambiguity_score": round(ambiguity_score, 4),
                "options": [],
                "message": answer
            }
