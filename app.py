"""Streamlit UI for the On-Device Grounded Campus AI Assistant (100% Local)."""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.assistant import GroundedAssistant
from src.governance import AuditLogger
from src.llm_client import LocalLLMClient
from src.retriever import HybridRetriever

DEFAULT_PDF = Path("data/AICTE_BTech_AI_DS_Model_Curriculum.pdf")
UPLOAD_DIR = Path("data/uploads")
EVAL_SUMMARY_JSON = Path("deliverables/eval_summary.json")
EVAL_DENSE_CSV = Path("deliverables/eval_results_dense.csv")
EVAL_HYBRID_CSV = Path("deliverables/eval_results_hybrid.csv")
UNIV_CSV = Path("deliverables/universities_25_scored.csv")
FIG_ABLATION = Path("deliverables/figures/ablation_comparison.png")
FIG_LATENCY = Path("deliverables/figures/latency_by_category.png")
FIG_UNIV = Path("deliverables/figures/top_universities_fit_score.png")

try:
    import pyarrow  # noqa: F401

    _PYARROW_OK = True
except Exception:
    _PYARROW_OK = False


def render_table(df: pd.DataFrame) -> None:
    """Render a DataFrame cleanly, falling back to scrollable HTML if pyarrow/NumPy mismatch occurs."""
    if _PYARROW_OK:
        st.dataframe(df, use_container_width=True)
        return

    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows_html = []
    for _, row in df.iterrows():
        cells = "".join(f"<td>{html.escape(str(v))}</td>" for v in row.tolist())
        rows_html.append(f"<tr>{cells}</tr>")
    table_html = (
        "<div style='overflow-x:auto; max-height:460px; overflow-y:auto; "
        "border:1px solid rgba(128,128,128,0.25); border-radius:8px;'>"
        "<table style='width:100%; border-collapse:collapse; font-size:0.86rem;'>"
        f"<thead style='position:sticky; top:0; background:#0F172A; color:#F8FAFC;'><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
        "<style>table th, table td { padding:6px 10px; border-bottom:1px solid rgba(128,128,128,0.18); text-align:left; vertical-align:top; }</style>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

st.set_page_config(
    page_title="On-Device Campus AI Assistant | Reducate.ai & Planto.ai",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_retriever(pdf_path: str) -> HybridRetriever:
    return HybridRetriever.from_pdf(pdf_path)


def main() -> None:
    st.title("🎓 On-Device Campus AI Assistant")
    st.caption(
        "100% Local SLM (<4B params via Ollama) • Zero Cloud Calls • "
        "Verifiable Page Citations • Medhara-Style Offline Audit Lineage"
    )

    with st.sidebar:
        st.header("⚙️ On-Device Configuration")
        st.success("🔒 Network Mode: Localhost Only (₹0/query)")

        uploaded = st.file_uploader("Upload another PDF (optional, >=40 pages)", type=["pdf"])
        if uploaded is not None:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            up_path = UPLOAD_DIR / uploaded.name
            up_path.write_bytes(uploaded.getvalue())
            active_pdf = str(up_path)
        else:
            active_pdf = str(DEFAULT_PDF)

        model_name = st.text_input("Local SLM (<4B via Ollama)", value="qwen3.5:2b")
        retrieval_mode = st.selectbox("Retrieval Mode", ["dense", "hybrid", "bm25"], index=0)
        top_k = st.slider("Retrieved Passages (Top-K)", min_value=2, max_value=8, value=5)
        use_gate = st.checkbox("Strict Confidence Abstention Gate", value=True)

        llm = LocalLLMClient(model=model_name)
        try:
            health = llm.health_check()
            st.info(f"Ollama Connected • Models: {', '.join(health['models'])}")
        except Exception as exc:
            st.error(f"Ollama not reachable at 127.0.0.1:11434 ({exc}). Start with `ollama serve`.")
            st.stop()

        with st.spinner("Loading local document index..."):
            retriever = load_retriever(active_pdf)
        stats = retriever.doc_stats
        st.markdown(
            f"**Document:** `{stats['doc_name']}`  \n"
            f"**Pages:** {stats['total_pages']} ({stats['content_pages']} content)  \n"
            f"**Chunks:** {stats['total_chunks']}  \n"
            f"**Index Cache:** {'Hit' if stats.get('loaded_from_cache') else 'Built'}"
        )

    tab_qa, tab_eval, tab_univ, tab_audit = st.tabs(
        ["💬 Ask & Cite", "📊 Evaluation & Ablation", "🏛️ 25 Private Universities", "🛡️ Audit Lineage"]
    )

    with tab_qa:
        col_q, col_presets = st.columns([3, 2])
        with col_presets:
            st.markdown("**Quick Test Prompts**")
            sample_qs = [
                "How many total credits are proposed for the four-year B.Tech in AI & DS?",
                "What are the 5 courses under Basic Science Courses [BS] and their credits?",
                "What is the passing criterion for theory and practical courses?",
                "Which two textbooks are listed for Machine Learning (PC208)?",
                "What is the hostel fee and mess charge at VIT Vellore?",
            ]
            for sq in sample_qs:
                if st.button(sq, use_container_width=True):
                    st.session_state["question_input"] = sq

        with col_q:
            question = st.text_area(
                "Ask a question about the syllabus document:",
                value=st.session_state.get("question_input", sample_qs[0]),
                height=100,
            )
            ask_clicked = st.button("Run On-Device Query", type="primary")

        if ask_clicked and question.strip():
            assistant = GroundedAssistant(
                retriever=retriever,
                llm=llm,
                audit_logger=AuditLogger(),
            )
            with st.spinner("Retrieving passages & running local <4B inference..."):
                resp = assistant.ask(
                    question.strip(),
                    top_k=top_k,
                    mode=retrieval_mode,
                    use_confidence_gate=use_gate,
                )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Decision", "Abstained" if resp.abstained else "Grounded Answer")
            m2.metric("Total Latency", f"{resp.latency_s:.2f} s")
            m3.metric("Ollama Model Memory", f"{resp.ollama_ram_mb:.0f} MB")
            m4.metric("GPU VRAM Used", f"{resp.ollama_vram_mb:.0f} MB")

            st.subheader("Answer")
            if resp.abstained:
                st.warning(resp.answer)
            else:
                st.success(resp.answer)

            st.subheader("Retrieved Source Passages & Citations")
            for item in resp.citations:
                c = item.chunk
                label = (
                    f"[{item.rank}] PDF Page {c.pdf_page}"
                    + (f" (Printed p.{c.printed_page})" if c.printed_page else "")
                    + f" • {c.section} • Score={item.score:.4f} (Dense={item.dense_score:.3f}, BM25={item.bm25_score:.2f})"
                )
                with st.expander(label, expanded=(item.rank <= 2)):
                    st.text(c.text)

    with tab_eval:
        if EVAL_SUMMARY_JSON.exists() and EVAL_DENSE_CSV.exists():
            summary = json.loads(EVAL_SUMMARY_JSON.read_text(encoding="utf-8"))
            st.subheader("Before vs After Controlled Ablation (25 Questions)")
            render_table(pd.DataFrame(summary["comparison"]))

            c_fig1, c_fig2 = st.columns(2)
            if FIG_ABLATION.exists():
                c_fig1.image(str(FIG_ABLATION), use_container_width=True)
            if FIG_LATENCY.exists():
                c_fig2.image(str(FIG_LATENCY), use_container_width=True)

            st.subheader("Per-Question Results — Dense-Only (96.0% Accuracy)")
            render_table(pd.read_csv(EVAL_DENSE_CSV))
            if EVAL_HYBRID_CSV.exists():
                with st.expander("View Ablation Per-Question Results — Hybrid RRF (88.0%)"):
                    render_table(pd.read_csv(EVAL_HYBRID_CSV))
        else:
            st.info("Run `python eval/run_eval.py` to populate live benchmark tables.")

    with tab_univ:
        if UNIV_CSV.exists():
            df_u = pd.read_csv(UNIV_CSV)
            st.subheader("25 Private Indian Universities — AI-Enabled Campus Fit Score")
            if FIG_UNIV.exists():
                st.image(str(FIG_UNIV), use_container_width=True)
            render_table(df_u)
        else:
            st.info("Run `python data_analysis/build_university_scoring.py` to populate university data.")

    with tab_audit:
        st.subheader("Local Execution Lineage (Zero Cloud Egress)")
        records = AuditLogger().read_recent(limit=30)
        if records:
            render_table(pd.DataFrame(records))
        else:
            st.info("No queries logged yet in this workspace.")


if __name__ == "__main__":
    main()
