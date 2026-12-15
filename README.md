# Industrial Manual RAG Demo

A local retrieval and question-answering prototype for technical manuals. The included example corpus is an EPA review-draft appendix on cyclone monitoring. It is public technical guidance; do not treat generated answers as operating instructions.

## What it does

- Extracts selectable PDF text while retaining the source filename and PDF page number.
- Chunks by page and nearby heading so results can be checked in the source.
- Compares BM25, MiniLM dense retrieval, and reciprocal-rank fusion on a small manually labeled question set.
- Uses Pleias-RAG-1B through Ollama for local answer generation; citation IDs must map to retrieved passages, with retrieved excerpts shown when an answer cannot be checked.

The benchmark measures retrieval ranking against labeled source pages. It does not establish that every generated claim is entailed by its citation, nor does it evaluate model abstention. Review the PDF before relying on any answer.

## Example document

`docs/epa-cam-cyclones-review-draft.pdf` is an excerpt from the U.S. EPA's *CAM Technical Guidance Document, Appendix B: Cyclones* (Review Draft, April 2002), pages B-108--B-114. The source is available from the [EPA](https://www.epa.gov/sites/default/files/2016-05/documents/draftcamappb.pdf). This example is included for retrieval demonstration and attribution; the project code does not include the manufacturer's manuals from the original local corpus.

## Run locally

Requirements: Python 3.10+, Ollama, and the Python packages in `requirements.txt`. The model and MiniLM embeddings download on first use.

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
ollama pull hf.co/PleIAs/Pleias-RAG-1B-gguf
```

From the repository root, build the local index and ask a question:

```bash
python prototype/rag_prototype.py ingest
python prototype/rag_prototype.py ask --query "How can cyclone performance be monitored?" --provider ollama --top-k 3
```

Ollama must be running for local answer generation. The vector index is generated under `prototype/index/` and is intentionally not tracked in Git; rebuild it after changing the PDFs or embedding model.

## Retrieval benchmark

The benchmark questions and expected source pages are in `prototype/benchmark_questions.json`. Run a deterministic lexical baseline:

```bash
python prototype/evaluate.py --methods bm25 --k 3
```

With the embedding dependencies installed, compare all three retrieval methods:

```bash
python prototype/evaluate.py --methods bm25,dense,hybrid --k 3
```

The script writes per-question results to `prototype/evaluation/retrieval_benchmark.csv`, which is generated locally and not committed by default. The two unanswerable questions are retained for manual review; the retrieval benchmark does not score answer generation.

## Tests

```bash
python -m unittest discover -s prototype/tests -v
```

## Limits

- PDF text extraction does not OCR scanned pages and may lose table or diagram structure.
- The citation check verifies that a citation points to retrieved text; it does not verify claim-level entailment.
- The demo is a single-process local prototype. It has no measured production capacity or deployment claim.
- The example document is a review draft. Verify procedures against current, approved site documentation.

## License

No license is granted for reuse of the project code. The EPA example document is attributed above; consult its source for provenance and applicable notices.

