import os
import html
import math

import streamlit as st


st.set_page_config(page_title="AI essay detector", page_icon="📝", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))

for key in ["HF_TOKEN", "MODEL_REPO"]:
    try:
        if key in st.secrets and key not in os.environ:
            os.environ[key] = st.secrets[key]
    except Exception:
        pass


@st.cache_resource(show_spinner="Loading the model. The first visit after a restart takes a minute or two...")
def load_detector():
    import detector
    return detector


st.html("""
<style>
:root{--ink:#17202c;--mute:#566171;--rule:#d5dae1;--panel:#fff;--accent:#1f3a5f;--ai:#a8323a;--hu:#0d7271;--mid:#8f5c00}
.block-container{max-width:1160px;padding-top:5.5rem;padding-bottom:3rem}
.head{border-bottom:2px solid var(--accent);padding-bottom:18px;margin-bottom:6px}
.head h1{font-family:"Source Serif",Georgia,serif;font-size:38px;font-weight:600;line-height:1.15;letter-spacing:-.01em;margin:0 0 8px;padding:0;color:var(--ink);text-wrap:balance}
.head p{font-size:17px;line-height:1.5;color:var(--mute);margin:0;max-width:70ch}
.panel{background:var(--panel);border:1px solid var(--rule);border-radius:8px;padding:20px 24px;color:var(--ink);box-sizing:border-box}
.panel h2{font-family:"Source Serif",Georgia,serif;font-size:21px;font-weight:600;line-height:1.3;margin:0 0 10px;padding:0}
.small{font-size:14px;line-height:1.5;color:var(--mute);margin:0}
.score{display:flex;align-items:baseline;gap:8px;line-height:1}
.score b{font-size:76px;font-weight:600;letter-spacing:-.03em;font-variant-numeric:tabular-nums}
.score span{font-size:20px;color:var(--mute)}
.verdict{font-size:24px;font-weight:600;line-height:1.3;margin:8px 0 22px}
.meter{position:relative;height:10px;border-radius:5px;background:linear-gradient(90deg,var(--hu) 0 30%,var(--mid) 30% 70%,var(--ai) 70% 100%)}
.meter i{position:absolute;top:-5px;width:20px;height:20px;box-sizing:border-box;background:var(--panel);border:5px solid var(--ink);border-radius:50%;transform:translateX(-50%)}
.ticks{display:grid;grid-template-columns:30% 40% 30%;font-size:14px;color:var(--mute);margin-top:10px;text-align:center}
.guess{border-top:1px solid var(--rule);margin-top:20px;padding-top:16px}
.guess strong{display:block;font-size:16px;font-weight:600;margin:2px 0 6px;color:var(--ink)}
.two{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:20px}
.why{margin:0;padding-left:18px;font-size:15px;line-height:1.5}
.why li{margin:0 0 8px;overflow-wrap:anywhere}
.sent{font-size:16px;line-height:1.9;margin:14px 0 0;overflow-wrap:anywhere}
.sent span{border-radius:3px;padding:2px 3px;-webkit-box-decoration-break:clone;box-decoration-break:clone}
.three{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:28px;margin-top:14px}
.nb{border-top:1px solid var(--rule);padding-top:12px;font-size:15px;line-height:1.5;overflow-wrap:anywhere}
.nb b{font-weight:600}
.nb p{margin:4px 0 0}
.empty{text-align:center;padding:72px 24px}
@media (max-width:800px){
.head h1{font-size:30px}
.two,.three{grid-template-columns:minmax(0,1fr)}
.three{gap:18px}
.panel{padding:18px}
}
</style>
""")


def log_odds(p):
    p = min(max(float(p), 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def sentence_effect(r, s):
    if "effect" in s:
        return s["effect"]
    return log_odds(r["p_stack"]) - log_odds(r["p_stack"] - s["delta"])


def color_for(score):
    if score > 70:
        return "var(--ai)"
    if score >= 30:
        return "var(--mid)"
    return "var(--hu)"


def show_score(r):
    c = color_for(r["score"])
    guess = ""
    if r["model_guess"]:
        parts = []
        for m in r["model_guess"]:
            if m["p"] < 0.005:
                continue
            parts.append(f'{html.escape(m["family"])} {m["p"] * 100:.0f}%')
        names = ", ".join(parts)
        if r["model_guess"][0]["p"] < 0.5:
            names = names + " (low confidence)"
        guess = (f'<div class="guess"><p class="small">Closest model family in the training data</p><strong>{names}</strong>'
                 f'<p class="small">Only the families in DAIGT V2 are known, mostly older models. Essays from newer '
                 f'models are matched to the nearest one.</p></div>')
    left = min(98, max(2, r["score"]))
    st.html(f"""
<div class="panel">
<h2>Result</h2>
<div class="score"><b style="color:{c}">{r["score"]:.0f}</b><span>out of 100</span></div>
<div class="verdict" style="color:{c}">{html.escape(r["verdict"])}</div>
<div class="meter"><i style="left:{left}%"></i></div>
<div class="ticks"><span>Human<br>below 30</span><span>Uncertain<br>30 to 70</span><span>AI<br>above 70</span></div>
{guess}
</div>""")


def show_details(r):
    items = ""
    for x in r["reasons"]:
        items = items + f"<li>{html.escape(x)}</li>"

    if r["sentences"]:
        big = max([0.05] + [abs(sentence_effect(r, s)) for s in r["sentences"]])
        spans = []
        for s in r["sentences"]:
            effect = sentence_effect(r, s)
            a = min(1, abs(effect) / big) * 45
            if effect > 0:
                col = "var(--ai)"
            else:
                col = "var(--hu)"
            spans.append(f'<span title="log-odds {effect:+.2f}" style="background:color-mix(in srgb,{col} {a:.0f}%,transparent)">'
                         f'{html.escape(s["text"])}</span>')
        body = ('<p class="small">Red pushes toward AI and teal toward human. Darker means a stronger effect within '
                'this essay. Hover over a sentence for its value in log-odds.</p><p class="sent">' + " ".join(spans) + "</p>")
    elif r["with_sentences"]:
        body = '<p class="small">Only one sentence, so there is nothing to compare.</p>'
    else:
        body = ""

    nbs = ""
    for n in r["neighbours"]:
        nbs = nbs + (f'<div class="nb"><b>{html.escape(n["label"])}</b> <span class="small">{html.escape(n["source"])}</span>'
                     f'<p>{html.escape(n["text"])}...</p></div>')

    if body:
        st.html(f"""
<div class="two">
<div class="panel"><h2>Sentence effects</h2>{body}</div>
<div class="panel"><h2>Why this score</h2><ul class="why">{items}</ul></div>
</div>""")
    else:
        st.html(f"""
<div class="panel"><h2>Why this score</h2><ul class="why">{items}</ul>
<p class="small" style="margin-top:14px">To see which sentences push the score, turn on "Highlight sentences" and check the essay again.</p></div>""")
    st.html(f"""
<div class="panel"><h2>Most similar training essays</h2>
<p class="small">Closest in meaning, by sentence embedding. They are shown for context and do not change the score.</p>
<div class="three">{nbs}</div></div>""")
    st.html(f'<p class="small">Checked in {r["seconds"]} s. Detectors make mistakes, especially on polished human '
            f'writing and edited AI text. Use this as evidence for review, not proof.</p>')


det = load_detector()

if "text" not in st.session_state:
    st.session_state.text = det.examples[1]["text"]
    st.session_state.run = True


def use_example(i):
    st.session_state.text = det.examples[i]["text"]
    st.session_state.run = True


def press_check():
    st.session_state.run = True


st.html("""
<div class="head"><h1>AI-Generated Essay Detector</h1>
<p>A stacked ensemble that estimates whether a student essay was written by a person or by a language model,
and shows what the estimate is based on.</p></div>""")

left, right = st.columns(2, gap="medium")
with left:
    st.text_area("Essay text (at least 20 words)", key="text", height=330)
    b1, b2 = st.columns(2, vertical_alignment="center")
    b1.button("Check essay", type="primary", on_click=press_check, use_container_width=True)
    b2.checkbox("Highlight sentences", key="highlight", help="Slower, because each sentence is tested separately")
    st.caption("Or try an example essay")
    ex_cols = st.columns(len(det.examples))
    for i in range(len(det.examples)):
        name = det.examples[i]["name"].replace(" essay from the test set", "").replace(" example", "")
        ex_cols[i].button(name, key=f"ex{i}", on_click=use_example, args=(i,),
                          help=det.examples[i]["name"] + ", source: " + det.examples[i]["source"], use_container_width=True)

with right:
    if st.session_state.get("run"):
        st.session_state.run = False
        text = st.session_state.text.strip()
        n_words = len(det.re.findall(r"[A-Za-z']+", text))
        if n_words < 20:
            st.session_state.result = None
            st.error("Please paste at least 20 words.")
        elif len(text) > 20000:
            st.session_state.result = None
            st.error("Please paste at most 20,000 characters.")
        else:
            with st.spinner("Analysing the essay..."):
                st.session_state.result = det.check(text, st.session_state.get("highlight", False))
    if st.session_state.get("result"):
        show_score(st.session_state.result)
    else:
        st.html('<div class="panel empty"><p class="small">The score and the explanation appear here.</p></div>')

if st.session_state.get("result"):
    show_details(st.session_state.result)

with st.expander("How it works"):
    st.markdown("""
1. **Features.** Frozen BERT, RoBERTa and DistilBERT turn the essay into numbers. A MiniLM sentence embedding and six style statistics are added.
2. **Selection.** The features are scaled, and the 500 most informative ones are kept.
3. **Ensemble.** Eight classifiers each make a prediction, and logistic regression combines them.
4. **Score.** The combined probability is calibrated to a score from 0 to 100.

The model was trained on student essays from the DAIGT V2 dataset, so other kinds of writing may be scored less reliably. Essays longer than 512 tokens are cut, as in training.
""")
