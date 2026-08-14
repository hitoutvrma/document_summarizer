import streamlit as st
import tempfile
import time

from rag.loader import load_pdf
from rag.splitter import split_text
from rag.embeddings import get_embedding_model
from rag.vectorstore import create_vectorstore
from rag.retriever import create_retriever
from rag.llm import get_llm
from rag.prompts import SUMMARY_PROMPT
from graph.workflow import create_workflow

from evaluation.metrics import (
    calculate_rouge,
    calculate_bertscore,
    evaluate_quality
)


st.set_page_config(
    page_title="Document Summarization and Evaluation",
    page_icon="📄",
    layout="wide"
)


st.title("📄 Document Summarization and Evaluation")

st.divider()


with st.sidebar:

    st.header("⚙️ Settings")

    model = st.selectbox(
        "Select Model",
        [
            "qwen",
            "llama",
            "mistral"
        ]
    )

    st.info(
        "FAISS is used for retrieval and "
        "LangGraph is used to orchestrate the workflow."
    )


# =========================================================
# UPLOAD PDF
# =========================================================

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


if uploaded_file:

    st.success(
        f"Uploaded: {uploaded_file.name}"
    )

    # -----------------------------------------------------
    # Process PDF
    # -----------------------------------------------------

    if "document_data" not in st.session_state:

        with st.spinner("Processing document..."):

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(
                    uploaded_file.getvalue()
                )

                pdf_path = temp_file.name


            text = load_pdf(pdf_path)

            chunks = split_text(text)

            embeddings = get_embedding_model()

            vectorstore = create_vectorstore(
                chunks,
                embeddings
            )

            retriever = create_retriever(
                vectorstore
            )

            st.session_state.document_data = {
                "text": text,
                "chunks": chunks,
                "retriever": retriever
            }


    data = st.session_state.document_data

    text = data["text"]
    chunks = data["chunks"]
    retriever = data["retriever"]


    # =====================================================
    # TABS
    # =====================================================

    tab1, tab2 = st.tabs(
        [
            "📋 Summary",
            "📊 Model Evaluation"
        ]
    )


    # =====================================================
    # TAB 1 — SUMMARY
    # =====================================================

    with tab1:

        st.subheader("Generate Summary")

        if st.button(
            "✨ Generate Summary",
            type="primary"
        ):

            with st.spinner(
                f"Generating summary using {model.upper()}..."
            ):

                llm = get_llm(model)

                workflow = create_workflow(
                    retriever,
                    llm,
                    SUMMARY_PROMPT
                )

                start = time.perf_counter()

                result = workflow.invoke({

                    "query":
                        "Provide a comprehensive "
                        "and accurate summary "
                        "of this document.",

                    "documents": [],

                    "context": "",

                    "summary": ""
                })

                end = time.perf_counter()

                summary = result["summary"]

                latency = round(
                    end - start,
                    2
                )


            st.divider()

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Model",
                    model.upper()
                )

            with col2:

                st.metric(
                    "Processing Time",
                    f"{latency}s"
                )


            st.subheader("📋 Summary")

            st.markdown(summary)


            st.divider()

            st.subheader(
                "🔍 Document Information"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.write(
                    f"**Characters:** {len(text):,}"
                )

            with col2:

                st.write(
                    f"**Chunks:** {len(chunks)}"
                )


    # =====================================================
    # TAB 2 — MODEL EVALUATION
    # =====================================================

    with tab2:

        st.subheader(
            "📊 Compare Open-Source Models"
        )

        st.write(
            "Compare Qwen, Llama and Mistral "
            "using the same document and reference summary."
        )


        # Reference summary
        reference = st.text_area(
            "Reference Summary",
            height=180,
            placeholder=(
                "Paste a human-written reference "
                "summary here..."
            )
        )


        if st.button(
            "🚀 Run Model Comparison",
            type="primary"
        ):

            if not reference.strip():

                st.warning(
                    "Please provide a reference summary "
                    "for evaluation."
                )

            else:

                models = [
                    "qwen",
                    "llama",
                    "mistral"
                ]

                evaluation_results = []


                for model_name in models:

                    st.write(
                        f"### Testing {model_name.upper()}"
                    )

                    progress = st.progress(0)

                    with st.spinner(
                        f"Generating {model_name.upper()} summary..."
                    ):

                        llm = get_llm(
                            model_name
                        )

                        workflow = create_workflow(
                            retriever,
                            llm,
                            SUMMARY_PROMPT
                        )

                        start = time.perf_counter()

                        result = workflow.invoke({

                            "query":
                                "Provide a comprehensive "
                                "and accurate summary "
                                "of this document.",

                            "documents": [],

                            "context": "",

                            "summary": ""
                        })

                        end = time.perf_counter()

                        summary = result[
                            "summary"
                        ]

                        latency = round(
                            end - start,
                            2
                        )


                    progress.progress(40)


                    # ROUGE
                    rouge = calculate_rouge(
                        reference,
                        summary
                    )

                    progress.progress(60)


                    # BERTScore
                    bertscore = calculate_bertscore(
                        reference,
                        summary
                    )

                    progress.progress(80)


                    # Quality
                    quality = evaluate_quality(
                        reference,
                        summary,
                        llm
                    )

                    progress.progress(100)


                    evaluation_results.append({

                        "Model":
                            model_name.upper(),

                        "ROUGE-L":
                            round(rouge, 4),

                        "BERTScore":
                            round(bertscore, 4),

                        "Quality":
                            quality,

                        "Latency (sec)":
                            latency
                    })


                # Save results
                st.session_state[
                    "evaluation_results"
                ] = evaluation_results


        # =================================================
        # SHOW RESULTS
        # =================================================

        if "evaluation_results" in st.session_state:

            st.divider()

            st.subheader(
                "🏆 Model Comparison"
            )

            results = (
                st.session_state[
                    "evaluation_results"
                ]
            )

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )


            st.info(
                "Higher ROUGE-L, BERTScore and Quality "
                "are better. Lower latency is better."
            )