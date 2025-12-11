import os
import time
import re
import random
from flask import Flask, request, jsonify, render_template
from gtts import gTTS
import torch
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, MarianTokenizer, MarianMTModel

# FIXED: Used double underscores __name__
app = Flask(__name__, template_folder="templates", static_folder="static")

# --- MODEL SETUP ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Device: {DEVICE}")

# UPGRADE: Switched to 'flan-t5-large' for better technical accuracy
SUMMARY_MODEL = "google/flan-t5-large" 
tokenizer = AutoTokenizer.from_pretrained(SUMMARY_MODEL)
summ_model = AutoModelForSeq2SeqLM.from_pretrained(SUMMARY_MODEL).to(DEVICE)
summ_model.eval()

# Semantic similarity model
semantic_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=DEVICE)

# Translation cache 
_translation_cache = {}

def get_translator(src, tgt):
    key = f"{src}-{tgt}"
    if key in _translation_cache:
        return _translation_cache[key]
    try:
        name = f"Helsinki-NLP/opus-mt-{src}-{tgt}"
        tok = MarianTokenizer.from_pretrained(name)
        mod = MarianMTModel.from_pretrained(name).to(DEVICE)
        _translation_cache[key] = (tok, mod)
        return tok, mod
    except:
        return None

# -----------------------------
# Helpers: cleaning
# -----------------------------
def clean_input_text(text):
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r'([.,;?!])([a-zA-Z])', r'\1 \2', text)
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# -----------------------------
# Summarize Logic (Core)
# -----------------------------
def summarize_chunk(chunk_text, min_len=50, max_len=200):
    # UPDATED PROMPT: Forces extraction of facts rather than "teaching"
    prefix = "extract the key technical facts and definitions from this text: " 
    
    inputs = tokenizer(prefix + chunk_text, return_tensors="pt",
                       truncation=True, max_length=512).to(DEVICE)

    out = summ_model.generate(
        inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        num_beams=4,
        do_sample=False,
        early_stopping=True,
        min_length=min_len,
        max_length=max_len,
        no_repeat_ngram_size=3,
        
        # RELAXED: Lowered from 2.0 to 1.2 to prevent cutting off too early
        repetition_penalty=1.2, 
        length_penalty=1.0
    )
    raw = tokenizer.decode(out[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return raw.strip()

# -----------------------------
# Sanitizer
# -----------------------------
INSTRUCTION_PATTERNS = [
    r"(?i)^summarize the following",
    r"(?i)^summarize:",
    r"(?i)^the text (above|below|provided) (is|contains|deals with)",
    r"(?i)^this article (summarizes|discusses|is about|provides a summary)",
    r"(?i)do not add (examples|details|introduction)",
    r"(?i)^please (summarize|do|provide)",
    r"^(summarize:)\s*", 
    r"(?i)^understand (the|how|that)", 
    r"(?i)(major|optimum|final|allow) (minimum|maximum|allocation|answer|frames)", 
    r"(?i)no required summary",
    r"(?i)frames assignments",
    r"(?i)we are left with a choice",
    r"(?i)in conclusion\s*[,:]*",
    r"(?i)^(in|to) summary\s*[,:]*",
    # EXPANDED: Catches "In this section", "You will learn", "This section covers"
    r"(?i)^(in|this) (section|chapter|text) (will|covers|discusses|you will)",
    r"(?i)^you will (learn|find out|discover)",
    r"(?i)^become familiar with"
]

def sanitize_summary(raw_summary):
    if not raw_summary:
        return raw_summary

    sentences = re.split(r'(?<=[\.\?\!])\s+', raw_summary.strip())
    cleaned_sents = []
    for s in sentences:
        s_stripped = s.strip()
        if len(s_stripped) < 10: continue

        is_instr = False
        for pat in INSTRUCTION_PATTERNS:
            if re.search(pat, s_stripped):
                is_instr = True
                break
        if is_instr: continue
        
        s_stripped = re.sub(r'^(summarize:)\s*', '', s_stripped, flags=re.IGNORECASE).strip()
        
        if s_stripped:
            s_stripped = s_stripped[0].upper() + s_stripped[1:]
            cleaned_sents.append(s_stripped)

    if not cleaned_sents:
        cleaned = raw_summary
        for pat in INSTRUCTION_PATTERNS:
             cleaned = re.sub(pat, ' ', cleaned).strip()
        cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip()
        return cleaned if cleaned else raw_summary

    final = " ".join(cleaned_sents)
    
    # Strip trailing punctuation
    final = re.sub(r'[\s,;()]+$', '', final).strip()
    if not final.endswith('.'):
        final += '.'
    
    return final

# -----------------------------
# Smart Summarizer
# -----------------------------
def smart_summarize(text):
    # Check token length of input safely
    try:
        input_tokens = len(tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=1024))
    except:
        input_tokens = len(text.split()) * 1.5

    word_count = len(text.split())
    
    # Case 1: Short/Medium Text (Single Pass)
    if input_tokens < 500:
        # INCREASED TARGETS: Aim for 50-80% length to ensure detail
        target_min = max(60, int(word_count * 0.5)) 
        target_max = min(400, int(word_count * 0.8))
        return summarize_chunk(text, min_len=target_min, max_len=target_max)

    # Case 2: Long Text (Multi-Pass Chunking)
    else:
        words = text.split()
        chunks, current = [], []
        max_chunk_tokens = 400 
        
        for w in words:
            cand = " ".join(current + [w])
            if len(tokenizer.encode(cand, add_special_tokens=False)) > max_chunk_tokens:
                chunks.append(" ".join(current))
                current = [w]
            else:
                current.append(w)
        if current:
            chunks.append(" ".join(current))

        partials = []
        for c in chunks:
            try:
                # Increased chunk summary length
                p = summarize_chunk(c, min_len=50, max_len=180)
                partials.append(p)
            except:
                partials.append(c[:300])

        combined = " ".join(partials)

        # Final Summary: significantly increased min_len
        final_summary = summarize_chunk(combined, min_len=150, max_len=450)
        return final_summary

# -----------------------------
# translate & tts helpers 
# -----------------------------
def translate_text(text, src="en", tgt="en"):
    if not text or src == tgt: return text
    sentences = re.split(r'(?<=[\.\?\!])\s+', text.strip())
    translated_sentences = []
    pair = get_translator(src, tgt)
    if not pair: return text 
    tok, mod = pair
    for sentence in sentences:
        if not sentence.strip(): continue
        try:
            batch = tok(sentence, return_tensors="pt", truncation=True, padding=True).to(DEVICE)
            out = mod.generate(**batch)
            translated_sentence = tok.decode(out[0], skip_special_tokens=True)
            translated_sentences.append(translated_sentence)
        except:
            translated_sentences.append(sentence)
    return " ".join(translated_sentences)

def text_to_speech(text, lang="en"):
    try:
        os.makedirs("static/audio", exist_ok=True)
        ts = int(time.time()*1000)
        fname = f"tts_{ts}.mp3"
        path = os.path.join("static/audio", fname)
        gTTS(text=text, lang=lang).save(path)
        return "/" + path
    except:
        return None

# -----------------------------
# quality metrics
# -----------------------------
def compute_quality(original, summary):
    try:
        if not original.strip() or not summary.strip():
             return 0.0, 0.0, "Weak", "Acceptable"
             
        e1 = semantic_model.encode(original, convert_to_tensor=True)
        e2 = semantic_model.encode(summary, convert_to_tensor=True)
        sim = util.pytorch_cos_sim(e1, e2).item()
    except:
        sim = 0.0
        
    ratio = len(summary.split()) / max(len(original.split()), 1)
    
    if sim > 0.82: q = "Excellent"; overall = "Optimal"
    elif sim > 0.65: q = "Good"; overall = "Acceptable"
    elif sim > 0.50: q = "Fair"; overall = "Acceptable"
    else: q = "Weak"; overall = "Needs Review"
        
    return sim, ratio, q, overall

# -----------------------------
# routes
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/summarize", methods=["POST"])
def summarize_api():
    data = request.json or {}
    txt = data.get("text", "")
    lang = data.get("language", "en")
    
    if not txt.strip(): return jsonify({"error": "Empty input"}), 400

    start_time = time.time()
    
    cleaned = clean_input_text(txt)
    
    # 1. Try Smart Summarize
    raw_summary = smart_summarize(cleaned)
    summary = sanitize_summary(raw_summary)
    
    # 2. Quality Check & Rescue
    try:
        e1 = semantic_model.encode(cleaned, convert_to_tensor=True)
        e2 = semantic_model.encode(summary, convert_to_tensor=True)
        sim_score = util.pytorch_cos_sim(e1, e2).item()
    except:
        sim_score = 0.0

    if sim_score < 0.20:
        # Fallback: Just summarize the first 500 tokens directly
        fallback_input = cleaned[:2000] # Approx chars for 500 tokens
        raw_summary = summarize_chunk(fallback_input, min_len=100, max_len=300)
        summary = sanitize_summary(raw_summary)
    
    translated = translate_text(summary, src="en", tgt=lang)
    sim, ratio, q, overall = compute_quality(cleaned, summary)
    audio = text_to_speech(translated, lang)
    
    end_time = time.time()
    
    return jsonify({
        "summary": translated,
        "semantic_similarity": sim,
        "compression_ratio": ratio,
        "quality": q,
        "overall_quality": overall,
        "audio_path": audio,
        "time_taken_s": f"{(end_time - start_time):.2f}"
    })

# FIXED: Used double underscores __name__ and __main__
if __name__ == "__main__":
    app.run(debug=True)