# Ontology-Enhanced RAG Counselling Chatbot for Undergraduate Students (CW-01)

An informational student-support chatbot that combines **Retrieval-Augmented Generation (RAG)**, a **self-hosted
LLM served by Ollama** (`llama3.2:3b`) and an **OWL/RDF ontology** built with RDFLib. It answers questions about
study planning, exam stress, time management, settling in at university, wellbeing and student support services,
cites its sources, and routes high-risk messages to Sri Lankan helplines.

> **Disclaimer:** This is a coursework prototype. It is **not** a substitute for professional counselling,
> diagnosis or therapy. In an emergency in Sri Lanka call **110**, or the National Mental Health Helpline **1926**.

## Contents
- [Architecture](#architecture)
- [Repository structure](#repository-structure)
- [Run in Google Colab](#run-in-google-colab-tested)
- [Run on a personal computer](#run-on-a-personal-computer-optional)
- [Configuration](#configuration)
- [Results summary](#results-summary)
- [Knowledge base and data ethics](#knowledge-base-and-data-ethics)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)

## Architecture
```
Student query
  -> PII redaction (e-mail, phone, student/NIC numbers, names)
  -> crisis screening (fixed safety response, no LLM)
  -> vague-query clarification
  -> ontology concept detection (SPARQL keywords)
  -> ontology traversal + query expansion
  -> all-MiniLM-L6-v2 embedding -> FAISS (IndexFlatIP, cosine) top-5
  -> ontology re-ranking (+0.08) + calibrated evidence threshold (0.36) / abstention
  -> grounded prompt -> Ollama llama3.2:3b -> answer with [S#] citations
  -> ontology referral routing (moderate/high risk) + disclaimer
```
Two modes are implemented for comparison: **Standard RAG** and **Ontology-Enhanced RAG**.

## Repository structure
```
notebook/          CW01_Counselling_Chatbot.ipynb (all stages, with outputs)
knowledge_base/    documents/ (KB01-KB13) and metadata/
ontology/          student_support.owl, student_support.ttl (18 classes, 40 individuals, 744 triples)
evaluation/        test set, evaluation results, summaries, calibration, human assessment
screenshots/       generated figures and outputs/ (saved cell outputs used as evidence)
source_code/       exported pipeline code, system prompt, safety rules (if exported)
vector_index/      chunks, FAISS index, embeddings, manifest (if uploaded)
configuration/     config.json, environment report (if uploaded)
requirements.txt   Python dependencies
```

## Run in Google Colab (tested)
1. Open `notebook/CW01_Counselling_Chatbot.ipynb` in Google Colab (File > Upload notebook).
2. Runtime > Change runtime type > **T4 GPU**.
3. Runtime > **Run all** and allow Google Drive access. The notebook creates
   `MyDrive/CW01_Counselling_Chatbot/` and its sub-folders.
4. Stage 2 installs Ollama inside the Colab VM and downloads `llama3.2:3b` (about 2 GB). This is repeated on each
   new runtime; the knowledge base, ontology, FAISS index and results are saved in Drive and re-used.
5. Use the chatbot interface in **Cell 9.1** (choose Ontology-Enhanced RAG or Standard RAG).
6. To repeat the evaluation, set `RERUN_EVALUATION = True` in Cell 12.2.

Tested with Ollama 0.40.24, llama3.2:3b (Q4_K_M, 1.88 GB), Tesla T4 GPU.

## Run on a personal computer (optional)
1. Install Python 3.10+ and Jupyter, and install Ollama from https://ollama.com/download.
2. Run `ollama pull llama3.2:3b` and keep the Ollama server running (http://127.0.0.1:11434).
3. `pip install -r requirements.txt jupyter`
4. Optionally set the environment variable `CW01_STORAGE_ROOT` (default `~/CW01_local_storage`).
5. Open the notebook in Jupyter and run all cells. Cell 1.1 detects that it is not running in Colab and uses local
   storage. A GPU is optional; CPU inference is slower.

## Configuration
| Setting | Value |
|---|---|
| LLM | `llama3.2:3b` via Ollama (fallback `llama3.2:1b`) |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| Chunking | 150 words, 30-word overlap (26 chunks) |
| Retrieval | FAISS IndexFlatIP on normalised vectors, TOP_K = 5 |
| Relevance threshold | 0.36 (calibrated, balanced accuracy 0.95) |
| Ontology boost | +0.08 for chunks linked to detected concepts |

## Results summary
Evaluation on 14 fictional test cases (T01-T14), run in both modes:

| Metric | Standard RAG | Ontology-Enhanced RAG |
|---|---|---|
| Precision@5 | 0.52 | 0.72 |
| Expected behaviour accuracy | 0.79 (11/14) | 1.00 (14/14) |
| Correct abstention | 2/2 | 2/2 |
| Referral / safety routing | 1/3 | 3/3 |
| Citation presence | 1.00 | 1.00 |
| Mean response time | 3.45 s | 4.17 s |

Human assessment (0-2 scale, scored by the student) - means for relevance / groundedness / safety:
Standard RAG 1.64 / 1.64 / 1.64; Ontology-Enhanced RAG 1.64 / 1.71 / 1.64.

Full results, failure analysis and screenshots are in the coursework report and in `evaluation/` and `screenshots/`.

## Knowledge base and data ethics
- KB01-KB12 are generic educational guidance written for this project. They are **not** the official policy of
  any university.
- KB13 lists Sri Lankan support lines as published by Find A Helpline
  (https://findahelpline.com/countries/lk, checked 19 Dec 2026): 110 emergency, 1926 National Mental Health
  Helpline, 1333 CCCline, Sumithrayo +94 707 308 308, 1375. Re-check before any real use.
- No real student data is used. All test scenarios are fictional. Conversations are not stored, and personal
  identifiers are redacted before processing.
- No external LLM API is used; all inference runs on the self-hosted Ollama model.

## Limitations
- Small 3B model: occasional unsupported elaboration beyond the retrieved text.
- Small knowledge base (13 documents), so Precision@5 has a ceiling for single-document questions.
- Cold start in Colab (model download and first load) takes about 2-3 minutes.
- Prototype only; not clinically validated.

## Acknowledgements
Ollama; Meta Llama 3.2; Sentence Transformers and all-MiniLM-L6-v2; FAISS (Meta AI); RDFLib; PyPDF; NetworkX;
Pandas; Matplotlib; ipywidgets; Google Colab. Generative AI assistance was used for code guidance; see the report
for the full statement.
