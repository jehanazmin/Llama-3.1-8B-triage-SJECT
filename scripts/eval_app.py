"""Auto evaluation page: add test data, point at the trained model, read the score.

    streamlit run eval_app.py

The model must already be served (Ollama, or any OpenAI-compatible endpoint such as vLLM or llama.cpp).
The test file needs the columns id, message, category, urgency, needs_human (same as data_starter.xlsx).
"""
import json, pathlib, sys, tempfile

import streamlit as st

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import auto_eval as ae   # noqa: E402
import score as scorer   # noqa: E402

st.set_page_config(page_title="Triage auto evaluation", layout="wide")
st.title("Triage auto evaluation")
st.caption("Sends every test message to your model, compares the answer with the label, and prints the score.")

with st.sidebar:
    st.header("1. The model")
    kind = st.radio("Served by", ["Ollama", "OpenAI-compatible endpoint"])
    if kind == "Ollama":
        host = st.text_input("Ollama address", "http://localhost:11434")
        model = st.text_input("Model name", "llama3.1:latest")
    else:
        url = st.text_input("Endpoint URL", "http://localhost:8000/v1")
        model = st.text_input("Model name", "")
        key = st.text_input("API key (if needed)", "none", type="password")
    st.header("2. Settings")
    pass_mark = st.slider("Pass mark (all three fields correct)", 0, 100, 70, 5, format="%d%%") / 100
    workers = st.number_input("Messages sent at once", 1, 16, 1)
    limit = st.number_input("Only the first N cases (0 = all)", 0, 1000, 0)

c1, c2 = st.columns(2)
with c1:
    st.subheader("3. Test data")
    up = st.file_uploader("Test file (.xlsx, .csv, .jsonl)", type=["xlsx", "csv", "jsonl", "json"])
    st.caption("No file: the 50 cases in data/test_raw.jsonl are used.")
with c2:
    st.subheader("4. Untuned model (optional)")
    base_up = st.file_uploader("Its predictions.jsonl, to show base against tuned", type=["jsonl"], key="base")

if st.button("Run evaluation", type="primary"):
    try:
        if up:
            tmp = pathlib.Path(tempfile.mkdtemp()) / up.name
            tmp.write_bytes(up.getvalue())
            cases = ae.load_cases(tmp)
        else:
            cases = ae.load_cases(HERE.parent / "data" / "test_raw.jsonl")
        if limit:
            cases = cases[:int(limit)]
        if kind == "Ollama":
            gen = ae.ollama_generate(model, host)
        else:
            if not model:
                st.error("Enter the model name.")
                st.stop()
            gen = ae.openai_generate(url, model, key)
        base = None
        if base_up:
            base = [json.loads(l) for l in base_up.getvalue().decode("utf-8").splitlines() if l.strip()]
        bar = st.progress(0.0, text="Asking the model...")
        res = ae.evaluate(gen, cases, pass_mark=pass_mark, workers=int(workers), base_preds=base,
                          progress=lambda d, n: bar.progress(d / n, text=f"Asked {d} of {n}"))
        bar.empty()
        st.session_state["res"] = res
        st.session_state["cases"] = cases
    except (ValueError, RuntimeError, OSError) as e:
        st.session_state.pop("res", None)
        st.error(f"Could not run: {e}")

res = st.session_state.get("res")
if res:
    s = res["summary"]
    st.divider()
    (st.success if res["passed"] else st.error)(
        f"{res['headline']}. Pass mark {100 * res['pass_mark']:.0f}%: {'PASS' if res['passed'] else 'FAIL'}")
    m = st.columns(5)
    m[0].metric("Category", scorer.pct(s["category_acc"]))
    m[1].metric("Urgency", scorer.pct(s["urgency_acc"]))
    m[2].metric("needs_human", scorer.pct(s["needs_human_acc"]))
    m[3].metric("needs_human recall", scorer.pct(s["needs_human_recall"]))
    m[4].metric("Only the JSON", scorer.pct(s["json_only"]))
    if res["errors"]:
        st.warning(f"{len(res['errors'])} call(s) failed and count as wrong. First: {next(iter(res['errors'].values()))}")

    st.subheader("Cases it got wrong")
    wrong = [{"id": c["id"], "slice": c["slice"], "message": c["message"], "gold": " / ".join(map(str, c["gold"])),
              "model said": " / ".join(map(str, c["got"])) if c["got"] else f"(unreadable: {c['problem']})"}
             for c in res["scored"]["cases"] if c["got"] != c["gold"]]
    st.dataframe(wrong, width="stretch", hide_index=True) if wrong else st.write("None.")

    with st.expander("Full report"):
        st.markdown(res["report_md"])
    d1, d2 = st.columns(2)
    d1.download_button("Download predictions.jsonl", "\n".join(json.dumps(p, ensure_ascii=False) for p in res["preds"]) + "\n", "predictions.jsonl")
    d2.download_button("Download report.md", res["report_md"], "report.md")
