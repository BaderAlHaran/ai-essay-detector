import os
import re
import gc
import json
import math
import time
import threading
from collections import Counter

import numpy as np
import joblib
import torch
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import snapshot_download


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_REPO = os.environ.get("MODEL_REPO", "BaderKBob/ai-essay-detector-files")
FILES = os.environ.get("FILES_DIR", os.path.join(HERE, "files"))
MAX_LEN = 512
N_SIDE = 2
MIN_SENTENCES = 6
SENT_CUT = 0.9884
torch.set_num_threads(int(os.environ.get("THREADS", 2)))

transformer_models = {
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
    "distilbert": "distilbert-base-uncased",
}
GROUP_NAMES = {
    "T": "Transformer embeddings",
    "C": "Contrastive embedding",
    "H": "Handcrafted statistics",
    "L": "LLaMA judge",
}

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


def handcrafted_features(text):
    words = []
    for w in re.findall(r"[A-Za-z']+", text):
        words.append(w.lower())
    n_words = len(words)
    if n_words == 0:
        return [0, len(text), 0, 0, 0, 0]

    avg_word_len = sum(len(w) for w in words) / n_words
    lexical_div = len(set(words)) / n_words

    n_sentences = len(re.findall(r"[.!?]+", text))
    if n_sentences == 0:
        n_sentences = 1
    syllables = 0
    for w in words:
        s = len(re.findall(r"[aeiouy]+", w))
        if w.endswith("e") and s > 1:
            s = s - 1
        if s < 1:
            s = 1
        syllables = syllables + s
    flesch = 206.835 - 1.015 * (n_words / n_sentences) - 84.6 * (syllables / n_words)

    counts = Counter(words)
    entropy = 0
    for c in counts.values():
        entropy = entropy - (c / n_words) * math.log2(c / n_words)

    return [n_words, len(text), avg_word_len, lexical_div, flesch, entropy]


if not os.path.exists(os.path.join(FILES, "detector.joblib")):
    print("downloading model files from", MODEL_REPO, "...")
    snapshot_download(repo_id=MODEL_REPO, repo_type="model", local_dir=FILES,
                      token=os.environ.get("HF_TOKEN") or None)

print("loading model files...")
det = joblib.load(os.path.join(FILES, "detector.joblib"))
groups_used = det["groups_used"]
group_of_col = det["group_of_col"]
medians = det["medians"]
scaler = det["scaler"]
selected = det["selected"]
stack = det["stack"]
sel_groups = group_of_col[selected]
learner_names = [name for name, _ in stack.estimators]

calibrator = joblib.load(os.path.join(FILES, "calibrator.joblib"))
att_path = os.path.join(FILES, "attributor.joblib")
if os.path.exists(att_path):
    attributor = joblib.load(att_path)
else:
    attributor = None

with open(os.path.join(FILES, "h_stats.json")) as fh:
    h_stats = json.load(fh)
with open(os.path.join(FILES, "examples.json"), encoding="utf-8") as fh:
    examples = json.load(fh)

print("loading tokenizers...")
tokenizers = {}
for short_name, hf_name in transformer_models.items():
    tokenizers[short_name] = AutoTokenizer.from_pretrained(hf_name)
print("ready")


def to_full(module, args):
    module.float()


def to_half(module, args, output):
    module.half()


def to_float(module, args, output):
    return output.float()


def load_encoder(short_name, hf_name):
    if short_name == "distilbert":
        model = AutoModel.from_pretrained(hf_name, dtype=torch.float16)
        layers = model.transformer.layer
    else:
        model = AutoModel.from_pretrained(hf_name, dtype=torch.float16, add_pooling_layer=False)
        layers = model.encoder.layer
    model = model.to(device)
    model.eval()
    for part in model.embeddings.children():
        if part is model.embeddings.word_embeddings:
            part.register_forward_hook(to_float)
        else:
            part.float()
    for layer in layers:
        layer.register_forward_pre_hook(to_full)
        layer.register_forward_hook(to_half)
    return model


def embed_T(batch):
    groups = [batch[:1]]
    for i in range(1, len(batch), 8):
        groups.append(batch[i:i + 8])
    parts = []
    for short_name, hf_name in transformer_models.items():
        tokenizer = tokenizers[short_name]
        model = load_encoder(short_name, hf_name)
        vectors = []
        with torch.no_grad():
            for group in groups:
                enc = tokenizer(group, padding=True, truncation=True,
                                max_length=MAX_LEN, return_tensors="pt").to(device)
                H = model(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                vectors.append(((H * mask).sum(dim=1) / mask.sum(dim=1)).cpu().numpy())
        parts.append(np.vstack(vectors))
        del model
        gc.collect()
    return np.hstack(parts)


lock = threading.Lock()


def log_odds(p):
    p = min(max(float(p), 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def check(text, with_sentences):
    with lock:
        t0 = time.time()
        result = explain(text, with_sentences)
        result["seconds"] = round(time.time() - t0, 1)
    return result


def explain(text, with_sentences):
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    sentences = sentences[:40]
    batch = [text]
    if with_sentences and len(sentences) >= MIN_SENTENCES:
        for i in range(len(sentences)):
            batch.append(" ".join(sentences[max(0, i - N_SIDE):i + N_SIDE + 1]))

    feats = {}
    feats["T"] = embed_T(batch)
    feats["C"] = np.full((len(batch), int((group_of_col == "C").sum())), np.nan, dtype=np.float32)
    rows = []
    for t in batch:
        rows.append(handcrafted_features(t))
    feats["H"] = np.array(rows, dtype=np.float32)
    feats["L"] = np.full((len(batch), 3), np.nan, dtype=np.float32)

    X_new = np.hstack([feats[g] for g in groups_used])
    Zs_new = scaler.transform(np.where(np.isnan(X_new), medians, X_new))[:, selected]
    p_stack_all = stack.predict_proba(Zs_new)[:, 1]
    p_stack = float(p_stack_all[0])

    score = float(calibrator.predict([p_stack])[0] * 100)

    if score < 30:
        verdict = "Likely human-written"
    elif score > 70:
        verdict = "Likely AI-generated"
    else:
        verdict = "Uncertain - needs human review"

    group_effect = {}
    for g in groups_used:
        Zo = Zs_new[:1].copy()
        Zo[:, sel_groups == g] = 0.0
        group_effect[g] = float(p_stack - stack.predict_proba(Zo)[0, 1])

    votes = {}
    for i in range(len(learner_names)):
        votes[learner_names[i]] = float(stack.estimators_[i].predict_proba(Zs_new[:1])[0, 1])

    sentence_scores = []
    if len(batch) > 1:
        for i in range(len(sentences)):
            p = float(p_stack_all[i + 1])
            sentence_scores.append({"text": sentences[i], "p": p, "margin": log_odds(p) - log_odds(SENT_CUT)})

    stylo = []
    for j in range(len(h_stats)):
        s = h_stats[j]
        x = float(feats["H"][0, j])
        d_h = abs(x - s["human_median"]) / (s["human_iqr"] or 1e-6)
        d_a = abs(x - s["ai_median"]) / (s["ai_iqr"] or 1e-6)
        if d_a < 0.8 * d_h:
            lean = "AI"
        elif d_h < 0.8 * d_a:
            lean = "human"
        else:
            lean = "neither"
        stylo.append({"name": s["name"], "value": x, "human": s["human_median"],
                      "ai": s["ai_median"], "lean": lean})

    model_guess = []
    if score >= 50 and attributor is not None:
        pr = attributor.predict_proba(Zs_new[:1])[0]
        for i in np.argsort(pr)[::-1][:3]:
            model_guess.append({"family": str(attributor.classes_[i]), "p": float(pr[i])})

    reasons = []
    for g, eff in sorted(group_effect.items(), key=lambda kv: -abs(kv[1])):
        if abs(eff) >= 0.02:
            if eff > 0:
                direction = "toward AI"
            else:
                direction = "toward human"
            reasons.append(f"{GROUP_NAMES[g]} pushed it {direction} ({eff:+.2f}).")
    for s in stylo:
        if (s["lean"] == "AI" and score >= 50) or (s["lean"] == "human" and score < 50):
            if s["name"].endswith("count"):
                d = 0
            else:
                d = 2
            reasons.append(f"{s['name'][0].upper() + s['name'][1:]} = {s['value']:,.{d}f}, closer to {s['lean']} essays "
                           f"(human median {s['human']:,.{d}f}, AI median {s['ai']:,.{d}f}).")
    if sentence_scores:
        n_ai_sentences = 0
        for s in sentence_scores:
            if s["margin"] >= 0:
                n_ai_sentences = n_ai_sentences + 1
        reasons.append(f"{n_ai_sentences} of {len(sentence_scores)} sentences read like AI when judged with their neighbours.")
    n_ai_votes = 0
    for v in votes.values():
        if v >= 0.5:
            n_ai_votes = n_ai_votes + 1
    reasons.append(f"{n_ai_votes} of {len(votes)} base classifiers vote AI.")

    groups = []
    for g, e in group_effect.items():
        groups.append({"name": GROUP_NAMES[g], "effect": e})

    return {"score": score, "verdict": verdict, "p_stack": p_stack, "model_guess": model_guess,
            "reasons": reasons, "sentences": sentence_scores, "groups": groups, "votes": votes,
            "stylo": stylo, "with_sentences": with_sentences}
