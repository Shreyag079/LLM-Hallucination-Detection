import html
import json
import pickle
import re
import urllib.error
import urllib.request

import matplotlib.pyplot as plt
import nltk
import numpy as np
import streamlit as st
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_SYSTEM_PROMPT = (
    "You are a careful assistant. Answer the user's question factually. "
    "If you are unsure, say what is uncertain instead of inventing details."
)


try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    STOP_WORDS = set(stopwords.words("english"))


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return " ".join(word for word in text.split() if word not in STOP_WORDS)


@st.cache_resource
def load_assets():
    model = pickle.load(open("model_files/model.pkl", "rb"))
    tfidf = pickle.load(open("model_files/tfidf.pkl", "rb"))
    scaler = pickle.load(open("model_files/scaler.pkl", "rb"))
    embedder = None
    embedder_error = None

    try:
        embedder = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    except Exception:
        try:
            embedder = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception as exc:
            embedder_error = (
                "Could not load the sentence-transformer model 'all-MiniLM-L6-v2'. "
                "Download it once in an environment with internet access or make sure "
                "it is already cached locally. "
                f"Details: {exc}"
            )

    return model, tfidf, scaler, embedder, embedder_error


model, tfidf, scaler, embedder, embedder_error = load_assets()


def get_linear_estimator(calibrated_model):
    calibrated = getattr(calibrated_model, "calibrated_classifiers_", [])
    if not calibrated:
        return None
    estimator = getattr(calibrated[0], "estimator", None)
    if estimator is not None and hasattr(estimator, "coef_"):
        return estimator
    return None


def call_ollama(prompt, model_name, system_prompt, timeout=120):
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            return body.get("response", "").strip(), None
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="ignore")
        return None, f"Ollama HTTP error {exc.code}: {details or exc.reason}"
    except Exception as exc:
        return None, (
            "Could not reach Ollama at http://localhost:11434. "
            "Make sure Ollama is running and the selected model is available. "
            f"Details: {exc}"
        )


def build_analysis(question, answer, reference, threshold):
    if embedder is None:
        raise RuntimeError(embedder_error or "Embedding model is unavailable.")

    combined_text = f"{question} {answer}".strip()
    cleaned_combined = clean_text(combined_text)

    emb = embedder.encode([cleaned_combined])
    tfidf_vec = tfidf.transform([cleaned_combined]).toarray()

    final_input = np.hstack([emb, tfidf_vec])
    scaled_input = scaler.transform(final_input)

    prob = model.predict_proba(scaled_input)[0]
    pred = int(prob[1] >= threshold)
    model_confidence = float(np.max(prob))

    similarity_score = None
    if reference.strip():
        emb_answer = embedder.encode([clean_text(answer)])
        emb_ref = embedder.encode([clean_text(reference)])
        similarity_score = float(cosine_similarity(emb_answer, emb_ref)[0][0])

    final_pred = pred
    final_confidence = model_confidence
    if similarity_score is not None and similarity_score > 0.75:
        final_pred = 0
        final_confidence = similarity_score

    risky_terms = extract_risky_terms(answer, scaled_input[0])

    return {
        "probabilities": prob,
        "prediction": pred,
        "model_confidence": model_confidence,
        "similarity_score": similarity_score,
        "final_prediction": final_pred,
        "final_confidence": final_confidence,
        "risky_terms": risky_terms,
    }


def extract_risky_terms(answer, scaled_vector):
    estimator = get_linear_estimator(model)
    if estimator is None:
        return []

    feature_names = tfidf.get_feature_names_out()
    emb_size = scaled_vector.shape[0] - len(feature_names)
    tfidf_scaled = scaled_vector[emb_size:]
    tfidf_coefs = estimator.coef_[0][emb_size:]

    contribution_by_term = {}
    answer_terms = clean_text(answer).split()

    for term in answer_terms:
        if term not in tfidf.vocabulary_:
            continue
        index = tfidf.vocabulary_[term]
        contribution = float(tfidf_scaled[index] * tfidf_coefs[index])
        if contribution > 0:
            contribution_by_term[term] = contribution_by_term.get(term, 0.0) + contribution

    ranked_terms = sorted(
        contribution_by_term.items(), key=lambda item: item[1], reverse=True
    )
    return ranked_terms[:8]


def highlight_answer(answer, risky_terms):
    if not risky_terms:
        return html.escape(answer)

    score_map = dict(risky_terms)
    max_score = max(score_map.values()) if score_map else 1.0

    def replacer(match):
        word = match.group(0)
        normalized = re.sub(r"[^a-zA-Z]", "", word).lower()
        score = score_map.get(normalized)
        if not score:
            return html.escape(word)
        alpha = 0.2 + 0.6 * (score / max_score)
        return (
            "<span style='background-color: rgba(255, 99, 71, "
            f"{alpha:.2f}); padding: 0.1rem 0.2rem; border-radius: 0.25rem;'>"
            f"{html.escape(word)}</span>"
        )

    highlighted = re.sub(r"\b[\w'-]+\b", replacer, answer)
    return highlighted.replace("\n", "<br>")


def build_initial_prompt(question, reference):
    if reference.strip():
        return (
            f"Question: {question}\n\n"
            f"Reference context:\n{reference}\n\n"
            "Answer the question using the reference context when relevant. "
            "If the reference does not fully support a claim, explicitly say so."
        )
    return question


def build_refinement_prompt(question, previous_answer, analysis, reference):
    risky_terms = [term for term, _ in analysis["risky_terms"]]
    risky_text = ", ".join(risky_terms) if risky_terms else "none clearly isolated"
    reference_block = (
        f"\nReference context:\n{reference}\n" if reference.strip() else "\n"
    )

    return (
        "Revise the answer to reduce hallucination risk.\n\n"
        f"Question:\n{question}\n"
        f"{reference_block}"
        f"Previous answer:\n{previous_answer}\n\n"
        "Detector feedback:\n"
        f"- Hallucination probability: {analysis['probabilities'][1]:.4f}\n"
        f"- Confidence: {analysis['final_confidence']:.4f}\n"
        f"- Risky terms: {risky_text}\n\n"
        "Instructions:\n"
        "- Keep only claims you can support.\n"
        "- Remove or soften unsupported specifics.\n"
        "- If uncertain, say you are uncertain.\n"
        "- Return only the improved answer."
    )


def render_attempt(attempt, index, threshold):
    analysis = attempt["analysis"]
    answer = attempt["answer"]

    st.markdown(f"### Attempt {index}")
    st.write(answer)

    if analysis["final_prediction"] == 1:
        st.error("Hallucinated Content")
    else:
        st.success("Likely Correct")

    st.write(f"Confidence: {analysis['final_confidence']:.4f}")
    st.progress(float(min(max(analysis["final_confidence"], 0.0), 1.0)))

    if analysis["final_confidence"] < 0.6:
        st.warning("Low confidence")
    elif analysis["final_confidence"] < 0.8:
        st.info("Moderate confidence")
    else:
        st.success("High confidence")

    st.caption(
        f"Decision threshold: {threshold:.2f} | "
        f"Hallucination probability: {analysis['probabilities'][1]:.4f} | "
        f"Correctness probability: {analysis['probabilities'][0]:.4f}"
    )

    if analysis["similarity_score"] is not None:
        st.caption(f"Reference similarity score: {analysis['similarity_score']:.4f}")

    fig, ax = plt.subplots()
    ax.bar(["Correct", "Hallucinated"], analysis["probabilities"])
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Likely risky words")
    if analysis["risky_terms"]:
        for term, score in analysis["risky_terms"]:
            st.write(f"- {term} ({score:.4f})")
    else:
        st.write("No strong hallucination-driving terms were isolated from the response.")

    st.markdown("#### Highlighted response")
    st.markdown(highlight_answer(answer, analysis["risky_terms"]), unsafe_allow_html=True)


st.set_page_config(page_title="Hallucination Detector", layout="centered")

st.title("Hallucination Detector + Ollama")
st.caption(
    "This version can generate with a local Ollama model, score the answer with your "
    "trained detector, and optionally ask Ollama to revise risky responses. "
    "This improves prompting behavior, not the underlying model weights."
)

question = st.text_area("Enter Question:", height=100)
reference = st.text_area("Optional Reference / Ground Truth Context", height=120)

mode = st.radio(
    "Response Source",
    ["Manual AI Response", "Generate with Ollama"],
    horizontal=True,
)
threshold = st.slider("Decision Threshold", 0.0, 1.0, 0.5)

manual_answer = ""
ollama_model = "llama3.2"
system_prompt = DEFAULT_SYSTEM_PROMPT
auto_refine = False
max_refinements = 1

if mode == "Manual AI Response":
    manual_answer = st.text_area("Enter AI Response:", height=150)
else:
    ollama_model = st.text_input("Ollama Model Name", value="llama3.2")
    system_prompt = st.text_area(
        "System Prompt",
        value=DEFAULT_SYSTEM_PROMPT,
        height=100,
    )
    auto_refine = st.checkbox("Auto-refine if hallucination is detected", value=True)
    max_refinements = st.slider("Maximum refinement rounds", 1, 3, 2)


if st.button("Analyze"):
    if embedder is None:
        st.error(embedder_error or "Embedding model is unavailable.")
    elif not question.strip():
        st.warning("Please enter a question.")
    elif mode == "Manual AI Response" and not manual_answer.strip():
        st.warning("Please enter the AI response to analyze.")
    else:
        attempts = []

        if mode == "Manual AI Response":
            analysis = build_analysis(question, manual_answer, reference, threshold)
            attempts.append(
                {
                    "answer": manual_answer,
                    "analysis": analysis,
                    "label": "manual",
                }
            )
        else:
            with st.spinner("Generating answer from Ollama..."):
                answer, error = call_ollama(
                    build_initial_prompt(question, reference),
                    ollama_model,
                    system_prompt,
                )

            if error:
                st.error(error)
                st.stop()

            analysis = build_analysis(question, answer, reference, threshold)
            attempts.append(
                {
                    "answer": answer,
                    "analysis": analysis,
                    "label": "initial",
                }
            )

            if auto_refine:
                for _ in range(max_refinements):
                    last_attempt = attempts[-1]
                    if last_attempt["analysis"]["final_prediction"] == 0:
                        break

                    refinement_prompt = build_refinement_prompt(
                        question,
                        last_attempt["answer"],
                        last_attempt["analysis"],
                        reference,
                    )

                    with st.spinner("Requesting a revised answer from Ollama..."):
                        revised_answer, error = call_ollama(
                            refinement_prompt,
                            ollama_model,
                            system_prompt,
                        )

                    if error:
                        st.warning(
                            "Refinement stopped because Ollama could not be reached again."
                        )
                        break

                    revised_analysis = build_analysis(
                        question, revised_answer, reference, threshold
                    )
                    attempts.append(
                        {
                            "answer": revised_answer,
                            "analysis": revised_analysis,
                            "label": "refined",
                        }
                    )

        best_attempt = min(
            attempts,
            key=lambda item: (
                item["analysis"]["final_prediction"],
                item["analysis"]["probabilities"][1],
            ),
        )

        st.subheader("Best Result")
        render_attempt(best_attempt, attempts.index(best_attempt) + 1, threshold)

        if len(attempts) > 1:
            st.subheader("Iteration History")
            for idx, attempt in enumerate(attempts, start=1):
                with st.expander(f"View attempt {idx} ({attempt['label']})", expanded=False):
                    render_attempt(attempt, idx, threshold)
