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


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Libre+Franklin:wght@400;600;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextArea textarea, button {font-family: "Libre Franklin", system-ui, sans-serif !important}
:root{--ink:#1a1817;--mute:#5e5450;--rule:#e8c4ba;--panel:#fff1ec;--ai:#990f3d;--hu:#0d7680;--mid:#9a5b00}
h1{font-weight:800 !important;letter-spacing:-.02em}
.panel{background:var(--panel);border:1px solid var(--rule);border-radius:6px;padding:16px 20px;margin-bottom:16px;color:var(--ink)}
.panel h3{font-size:18px;font-weight:800;margin:0 0 8px;padding:0}
.small{font-size:13px;color:var(--mute)}
.score{display:flex;align-items:baseline;gap:8px;line-height:1}
.score b{font-size:84px;font-weight:800;letter-spacing:-.04em}
.verdict{font-size:22px;font-weight:800;margin:6px 0 4px}
.meter{position:relative;height:12px;border-radius:6px;margin:14px 0 4px;background:linear-gradient(90deg,var(--hu) 0 30%,var(--mid) 30% 70%,var(--ai) 70% 100%);opacity:.85}
.meter i{position:absolute;top:-5px;width:4px;height:22px;background:var(--ink);border-radius:2px;transform:translateX(-50%)}
.ticks{display:flex;justify-content:space-between;font-size:13px;color:var(--mute)}
.sent{line-height:2;font-size:15px;margin:0}
.sent span{border-radius:3px;padding:1px 2px}
.b{display:grid;grid-template-columns:minmax(8em,12em) minmax(0,1fr) 3.6em;gap:10px;align-items:center;padding:5px 0;border-top:1px solid var(--rule);font-size:14px}
.bar{height:9px;border-radius:2px}
.num{text-align:right;font-variant-numeric:tabular-nums;font-size:13px;white-space:nowrap}
.panel table{border-collapse:collapse;width:100%;font-size:14px}
.panel th,.panel td{padding:6px 8px;border-bottom:1px solid var(--rule);text-align:right;font-variant-numeric:tabular-nums}
.panel th:first-child,.panel td:first-child{text-align:left}
.panel th{font-size:13px;color:var(--mute);font-weight:600}
.nb{border-top:1px solid var(--rule);padding:8px 0;font-size:14px}
</style>
""", unsafe_allow_html=True)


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


def bar_row(name, width, color, number):
    return (f'<div class="b"><div>{html.escape(name)}</div>'
            f'<div><div class="bar" style="width:{width:.1f}%;background:{color}"></div></div>'
            f'<div class="num">{number}</div></div>')


def show_result(r):
    c = color_for(r["score"])
    guess = ""
    if r["model_guess"]:
        parts = []
        for m in r["model_guess"]:
            parts.append(f'{html.escape(m["family"])} {m["p"] * 100:.0f}%')
        guess = '<p class="small" style="margin-top:6px">Closest model family in the training data: ' + ", ".join(parts)
        if r["model_guess"][0]["p"] < 0.5:
            guess = guess + " (low confidence)"
        guess = guess + ('<br>Only knows the families in DAIGT V2 (mostly older models), so essays from newer '
                         'models such as recent GPT versions are matched to the nearest one.</p>')
    left = min(99.5, max(0.5, r["score"]))
    st.markdown(f"""
<div class="panel">
<div class="score" style="color:{c}"><b>{r["score"]:.0f}</b><span>/100</span></div>
<div class="verdict" style="color:{c}">{html.escape(r["verdict"])}</div>{guess}
<div class="meter"><i style="left:{left}%"></i></div>
<div class="ticks"><span>Human</span><span>30</span><span>70</span><span>AI</span></div>
</div>""", unsafe_allow_html=True)

    items = ""
    for x in r["reasons"]:
        items = items + f"<li>{html.escape(x)}</li>"
    st.markdown(f'<div class="panel"><h3>Why</h3><ul>{items}</ul></div>', unsafe_allow_html=True)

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
        body = " ".join(spans)
    elif r["with_sentences"]:
        body = '<span class="small">Only one sentence, so there is nothing to compare.</span>'
    else:
        body = '<span class="small">Tick "Highlight sentences" to see which sentences push the score.</span>'
    st.markdown(f'<div class="panel"><h3>Sentences</h3><p class="small">Red pushes toward AI, teal toward human. '
                f'The strongest sentence in this essay gets the darkest colour. Effects are in log-odds, so they stay '
                f'visible even when the score is near 100. Hover a sentence for its value.</p><p class="sent">{body}</p></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    rows = ""
    for g in r["groups"]:
        if g["effect"] > 0:
            col = "var(--ai)"
        else:
            col = "var(--hu)"
        rows = rows + bar_row(g["name"], min(100, abs(g["effect"]) * 100), col, f'{g["effect"]:+.3f}')
    col1.markdown(f'<div class="panel"><h3>Feature groups</h3>{rows}<p class="small" style="margin-top:8px">'
                  f'Change in probability when the group is reset to the training average.</p></div>', unsafe_allow_html=True)
    rows = ""
    for name, v in r["votes"].items():
        if v >= 0.5:
            col = "var(--ai)"
        else:
            col = "var(--hu)"
        rows = rows + bar_row(name, v * 100, col, f"{v:.2f}")
    col2.markdown(f'<div class="panel"><h3>Base classifier votes</h3>{rows}<p class="small" style="margin-top:8px">'
                  f"Each model's probability of AI.</p></div>", unsafe_allow_html=True)

    rows = ""
    for s in r["stylo"]:
        rows = rows + (f'<tr><td>{html.escape(s["name"])}</td><td>{s["value"]:.2f}</td><td>{s["human"]:.2f}</td>'
                       f'<td>{s["ai"]:.2f}</td><td>{html.escape(s["lean"])}</td></tr>')
    st.markdown(f'<div class="panel"><h3>Style statistics</h3><table><thead><tr><th>Feature</th><th>This essay</th>'
                f'<th>Human median</th><th>AI median</th><th>Closer to</th></tr></thead><tbody>{rows}</tbody></table></div>',
                unsafe_allow_html=True)

    nbs = ""
    for n in r["neighbours"]:
        nbs = nbs + (f'<div class="nb"><b>{html.escape(n["label"])}</b> <span class="small">{html.escape(n["source"])}</span>'
                     f'<br>{html.escape(n["text"])}...</div>')
    st.markdown(f'<div class="panel"><h3>Most similar training essays</h3>{nbs}</div>', unsafe_allow_html=True)
    st.markdown(f'<p class="small">Checked in {r["seconds"]} s. Detectors make mistakes, especially on polished human '
                f'writing and edited AI text. Use this as evidence for review, not proof.</p>', unsafe_allow_html=True)


det = load_detector()

if "text" not in st.session_state:
    st.session_state.text = det.examples[-1]["text"]
    st.session_state.run = True


def use_example(i):
    st.session_state.text = det.examples[i]["text"]
    st.session_state.run = True


def press_check():
    st.session_state.run = True


st.title("Is this essay AI-generated?")
with st.container():
    left, right = st.columns([1, 1.1], gap="large")
    with left:
        st.text_area("Paste an essay (at least 20 words). Long essays are cut at 512 tokens, like in training.",
                     key="text", height=340)
        b1, b2 = st.columns([1, 2])
        b1.button("Check essay", type="primary", on_click=press_check, use_container_width=True)
        b2.checkbox("Highlight sentences (slower)", key="highlight")
        st.caption("Examples:")
        ex_cols = st.columns(len(det.examples))
        for i in range(len(det.examples)):
            ex_cols[i].button(det.examples[i]["name"], key=f"ex{i}", on_click=use_example, args=(i,),
                              help=det.examples[i]["source"], use_container_width=True)
        st.caption("Runs the reproduced dataset-1 model on a free CPU: frozen BERT, RoBERTa and DistilBERT, a sentence "
                   "embedding and 6 style statistics, combined by an 8-model stacked ensemble. A check takes a few "
                   "seconds, and sentence highlighting longer. Trained on student essays only.")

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
                with st.spinner("Running the encoders and the ensemble on CPU..."):
                    st.session_state.result = det.check(text, st.session_state.get("highlight", False))
        if st.session_state.get("result"):
            show_result(st.session_state.result)
        else:
            st.markdown('<div class="panel small" style="text-align:center;padding:40px">'
                        'The score, the likely model and the reasons appear here.</div>', unsafe_allow_html=True)
