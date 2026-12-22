import os
import re
import gc
import json
import math
import time
import threading
from collections import Counter

import numpy as np
import pandas as pd
import joblib
import faiss
import torch
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer
from huggingface_hub import snapshot_download


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_REPO = os.environ.get("MODEL_REPO", "BaderKBob/ai-essay-detector-files")
FILES = os.environ.get("FILES_DIR", os.path.join(HERE, "files"))
MAX_LEN = 512
K_NB = 3
LAZY = os.environ.get("LAZY", "1") == "1"
torch.set_num_threads(int(os.environ.get("THREADS", 2)))

transformer_models = {
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
    "distilbert": "distilbert-base-uncased",
}
ST_NAME = "sentence-transformers/all-MiniLM-L6-v2"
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
alpha = det["alpha"]
sel_groups = group_of_col[selected]
learner_names = [name for name, _ in stack.estimators]

calibrator = joblib.load(os.path.join(FILES, "calibrator.joblib"))
att_path = os.path.join(FILES, "attributor.joblib")
if os.path.exists(att_path):
    attributor = joblib.load(att_path)
else:
    attributor = None

C_train = np.ascontiguousarray(np.load(os.path.join(FILES, "C_train.npy")))
index = faiss.IndexFlatL2(C_train.shape[1])
index.add(C_train)
train_rows = pd.read_pickle(os.path.join(FILES, "train_rows.pkl"))
train_labels = train_rows["label"].values.astype(int)

with open(os.path.join(FILES, "h_stats.json")) as fh:
    h_stats = json.load(fh)
with open(os.path.join(FILES, "examples.json"), encoding="utf-8") as fh:
    examples = json.load(fh)

print("loading encoders on", device, "...")
tokenizers = {}
encoders = {}
for short_name, hf_name in transformer_models.items():
    tokenizers[short_name] = AutoTokenizer.from_pretrained(hf_name)
    if not LAZY:
        model = AutoModel.from_pretrained(hf_name).to(device)
        model.eval()
        encoders[short_name] = model
st_model = SentenceTransformer(ST_NAME, device=device)
print("ready")


def embed_T(batch):
    parts = []
    for short_name, hf_name in transformer_models.items():
        tokenizer = tokenizers[short_name]
        if LAZY:
            model = AutoModel.from_pretrained(hf_name).to(device)
            model.eval()
        else:
            model = encoders[short_name]
        vectors = []
        with torch.no_grad():
            for i in range(0, len(batch), 8):
                enc = tokenizer(batch[i:i + 8], padding=True, truncation=True,
                                max_length=MAX_LEN, return_tensors="pt").to(device)
                H = model(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                vectors.append(((H * mask).sum(dim=1) / mask.sum(dim=1)).cpu().numpy())
        parts.append(np.vstack(vectors))
        if LAZY:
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
    if with_sentences and len(sentences) > 1:
        for i in range(len(sentences)):
            batch.append(" ".join(sentences[:i] + sentences[i + 1:]))

    feats = {}
    if "T" in groups_used:
        feats["T"] = embed_T(batch)
    feats["C"] = st_model.encode(batch, normalize_embeddings=True).astype(np.float32)
    rows = []
    for t in batch:
        rows.append(handcrafted_features(t))
    feats["H"] = np.array(rows, dtype=np.float32)
    feats["L"] = np.full((len(batch), 3), np.nan, dtype=np.float32)

    X_new = np.hstack([feats[g] for g in groups_used])
    Zs_new = scaler.transform(np.where(np.isnan(X_new), medians, X_new))[:, selected]
    p_stack_all = stack.predict_proba(Zs_new)[:, 1]
    p_stack = float(p_stack_all[0])

    _, nb = index.search(np.ascontiguousarray(feats["C"][:1]), K_NB)
    nb_rows = nb[0]
    p_final = (1 - alpha) * p_stack + alpha * train_labels[nb_rows].mean()
    score = float(calibrator.predict([p_final])[0] * 100)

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

    sentence_delta = []
    if len(batch) > 1:
        for i in range(len(sentences)):
            effect = log_odds(p_stack) - log_odds(p_stack_all[i + 1])
            sentence_delta.append({"text": sentences[i], "delta": float(p_stack - p_stack_all[i + 1]),
                                   "effect": float(effect)})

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
    reasons.append(f"{int(train_labels[nb_rows].sum())} of its {K_NB} most similar training essays are AI-generated.")
    for s in sorted(sentence_delta, key=lambda t: -t["effect"])[:2]:
        if s["effect"] > 0.05:
            reasons.append(f'Most AI-like sentence (log-odds +{s["effect"]:.2f}): "{s["text"][:120]}"')
    n_ai_votes = 0
    for v in votes.values():
        if v >= 0.5:
            n_ai_votes = n_ai_votes + 1
    reasons.append(f"{n_ai_votes} of {len(votes)} base classifiers vote AI.")

    neighbours = []
    for r in nb_rows:
        if train_labels[r]:
            who = "AI"
        else:
            who = "Human"
        neighbours.append({"label": who, "source": str(train_rows["source"].iloc[r]),
                           "text": train_rows["snippet"].iloc[r]})

    groups = []
    for g, e in group_effect.items():
        groups.append({"name": GROUP_NAMES[g], "effect": e})

    return {"score": score, "verdict": verdict, "p_stack": p_stack, "model_guess": model_guess,
            "reasons": reasons, "sentences": sentence_delta, "groups": groups, "votes": votes,
            "stylo": stylo, "neighbours": neighbours, "with_sentences": len(batch) > 1}
