# Ontology-Enhanced RAG Counselling Chatbot for Undergraduate Students (CW-01)

An informational student-support chatbot that combines **Retrieval-Augmented Generation (RAG)**,
a **self-hosted LLM through Ollama** (llama3.2:3b) and an **OWL/RDF ontology** (RDFLib).
It is **not** a substitute for professional counselling, diagnosis or therapy.

## Architecture
Query -> PII redaction -> safety screening -> ontology concept detection (SPARQL) -> ontology traversal and
query expansion -> all-MiniLM-L6-v2 embedding -> FAISS retrieval -> ontology re-ranking and evidence threshold ->
grounded prompt -> Ollama generation -> ontology referral routing -> answer with sources.
See `screenshots/fig_architecture_diagram.png`.

## Repository structure
```
notebook/          Colab notebook (all stages)
source_code/       exported pipeline code, system prompt, safety rules
knowledge_base/    documents/ (KB01-KB13) and metadata/
ontology/          student_support.owl, student_support.ttl
vector_index/      chunks.json/.csv, faiss_index.bin, chunk_embeddings.npy, index_manifest.json
evaluation/        test_set.json, evaluation_results.csv, summaries, traces, calibration
screenshots/       generated figures and outputs/ (saved cell outputs)
configuration/     config.json, environment_report.json, logs
```

## Run in Google Colab (tested configuration)
1. Upload `notebook/CW01_Counselling_Chatbot.ipynb` to Colab.
2. Runtime > Change runtime type > **T4 GPU**.
3. Runtime > Run all, and authorise Google Drive. The notebook creates `MyDrive/CW01_Counselling_Chatbot/`.
4. Ollama is installed in the Colab VM and `llama3.2:3b` is downloaded (~2 GB, re-downloaded on each new runtime).
   Saved indexes, ontology and results are re-used from Drive on later runs.
5. Use the chatbot in Stage 9. Set `RERUN_EVALUATION = True` in Cell 12.2 to repeat the evaluation.

## Run on a personal computer (local hosting option)
1. Install Python 3.10+ and Jupyter, and install Ollama from https://ollama.com/download.
2. `ollama pull llama3.2:3b` and make sure the Ollama app/server is running (http://127.0.0.1:11434).
3. `pip install -r requirements.txt jupyter`
4. Optionally set `CW01_STORAGE_ROOT` to a folder for project files (default `~/CW01_local_storage`).
5. Open the notebook in Jupyter and run all cells. Cell 1.1 detects that it is not in Colab and uses local storage;
   Cell 2.1 uses the locally installed Ollama. A GPU is optional (CPU inference is slower).

## Configuration
All settings are in `configuration/config.json` (model, temperature, chunk size 150 words, overlap
30, TOP_K 5, calibrated relevance threshold 0.36, ontology boost
0.08).

## Knowledge base and data ethics
KB01-KB12 are generic educational guidance written for this project (source URLs listed in the metadata where
public sources were consulted); they are not the official policy of any university. KB13 lists Sri Lankan support
lines as published by Find A Helpline (https://findahelpline.com/countries/lk, checked 19 Dec 2026) and must be
re-checked before real use. No real student data is used; all test scenarios are fictional; conversations are
not stored.

## Acknowledgements
Ollama; Meta Llama 3.2; Sentence Transformers and all-MiniLM-L6-v2; FAISS (Meta AI); RDFLib; PyPDF; NetworkX;
Pandas; Matplotlib; ipywidgets; Google Colab. Generative AI assistance was used for code guidance; see the report
for the full statement.
