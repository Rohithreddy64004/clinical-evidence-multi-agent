# Clinical Evidence Intelligence

**A multi-agent engineering demonstration for screening clinical literature, building a source-grounded evidence summary, and pausing for human review.** It is not a clinical decision-support system and must not be used to guide patient care.

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangGraph](https://img.shields.io/badge/Workflow-LangGraph-1C3C3C)](https://www.langchain.com/langgraph)
[![Pydantic](https://img.shields.io/badge/Validation-Pydantic%20v2-E92063)](https://docs.pydantic.dev/)

## Project overview

This project demonstrates a bounded workflow for literature discovery, eligibility screening, evidence extraction, and review. It keeps screening rules, source checks, and delivery approval under application control.

### Problem statement

Evidence reviews involve multiple steps where inconsistent screening, weak citation traceability, or unreviewed generated text can undermine confidence in a summary. This demonstration explores how to make those steps explicit and auditable without presenting model output as verified clinical evidence.

The application combines a small, fictional synthetic dataset with optional PubMed retrieval. It preserves those source types separately throughout retrieval, screening, summary generation, and reporting. Synthetic records are test data, not real studies or clinical findings.

## Key features

- Synthetic semantic retrieval using FastEmbed with FAISS or a NumPy fallback.
- Optional PubMed E-utilities search with date filtering and bounded retries.
- Deterministic, explainable eligibility screening.
- Groq-first structured summarization and Critic review, with Gemini as a secondary provider and deterministic fallback.
- Local Pydantic, source-grounding, exact-excerpt, citation, and business-rule validation.
- LangGraph workflow with bounded revision and a mandatory human-review pause before email delivery.
- Streamlit interface for research, screening, evidence, agent execution, saved workflows, and human review.
- Offline synthetic evaluation and automated tests.

## Multi-agent architecture

```mermaid
flowchart LR
    Q[Research question and date range] --> Search[Search and Retrieval Agent]
    Search --> Synthetic[Synthetic RAG<br/>FastEmbed and vector store]
    Search --> PubMed[Optional PubMed<br/>ESearch and EFetch]
    Synthetic --> Sources[Separate source records]
    PubMed --> Sources
    Sources --> Eligibility[Deterministic Eligibility Agent]
    Eligibility --> Summarizer[Summarizer Agent]
    Summarizer --> Providers[Groq primary<br/>Gemini backup<br/>Deterministic fallback]
    Providers --> Validation[Local schema and evidence validation]
    Validation --> Critic[Critic Agent]
    Critic --> Review[Human Review and Approval]
    Review -->|Explicit approval| Gmail[Optional Gmail delivery]
    Review -->|Reject or request changes| Stop[Stop or return for review]
```

## Technology stack

| Area | Technologies |
|---|---|
| Language and models | Python 3.12+, Pydantic v2, Pydantic Settings |
| User interface | Streamlit |
| Workflow orchestration | LangGraph with SQLite checkpoints |
| Synthetic retrieval | FastEmbed, ONNX Runtime, FAISS; NumPy fallback |
| Live providers | Groq primary; Google Gemini backup |
| External literature source | PubMed E-utilities |
| Optional tracing | Opik |
| Optional delivery | Gmail API with OAuth |
| Testing | pytest |

## Agents and human review

### Search and Retrieval Agent

Loads the versioned synthetic dataset and retrieves relevant records through the synthetic vector store. When live PubMed mode is explicitly enabled, it also searches PubMed and fetches available record metadata and abstracts. PubMed and synthetic records remain separately typed and are not merged into a single source category.

### Eligibility Screening Agent

Applies the configured inclusion and exclusion criteria deterministically. Each decision records its status and rationale. Eligibility is not delegated to an LLM; unclear evidence can be marked for human review.

### Summarizer Agent

Builds a structured report and evidence table from eligible records. Provider order is Groq, then Gemini for configured recoverable Groq failures, then deterministic fallback. Every accepted response is checked locally against the same Pydantic schemas and source-grounding rules. Citations are resolved by the application to original records and validated excerpts; the model does not create study metadata or citation IDs.

### Critic Agent

Checks the report against the evidence table, screening decisions, and included source text. Deterministic checks validate citations, eligibility, source separation, and supported study details; a live provider may add semantic review. A bounded revision can be attempted when Critic findings require correction. Invalid output fails closed to deterministic behavior and cannot bypass evidence validation.

### Human Review and Approval

The workflow pauses with the exact prepared recipient, subject, body, and content hash. Only an explicit approval of that exact content can resume the optional Gmail delivery path. Rejection does not send; requested changes return to a fresh approval pause. Tests and workflow startup do not send email.

## RAG and synthetic dataset

The supplied dataset, `data/synthetic_clinical_abstracts.json`, contains eight fictional abstracts. The application does not rewrite it. FastEmbed generates normalized document and query vectors; the store searches with FAISS when available and otherwise uses NumPy. The current workflow builds the synthetic index in memory for each run. A separate save/load API exists, but persisted indexes are not wired into workflow startup.

Synthetic retrieval only returns synthetic records. PubMed records are retrieved through a separate adapter and retain their PMID and source metadata. A synthetic citation must never be reported as a PubMed finding. The embedding model may need to download on its first use; no PubMed, Groq, Gemini, Opik, or Gmail credentials are required for an offline synthetic workflow.

## Workflow execution lifecycle

```mermaid
flowchart TD
    Start[Research question] --> Retrieve[Retrieve synthetic records<br/>and optional PubMed records]
    Retrieve --> Screen[Apply deterministic eligibility criteria]
    Screen --> Summarize[Summarize included records]
    Summarize --> Validate[Validate schema, excerpts,<br/>citations, and source records]
    Validate --> Critique[Critic validation]
    Critique -->|Findings and one bounded revision| Revise[Revise and revalidate]
    Revise --> Critique
    Critique -->|Validated| Prepare[Prepare exact email draft and hash]
    Prepare --> Pause[Pause for human approval]
    Pause -->|Approved explicitly| Deliver[Optional Gmail delivery]
    Pause -->|Rejected| End[Stop without sending]
    Pause -->|Changes requested| NewReview[Prepare revised draft<br/>and request fresh approval]
```

The Streamlit app is a thin interface to the workflow; it does not duplicate agent logic. Supported source modes are synthetic only and synthetic plus PubMed. PubMed-only mode is not currently supported.

## Screenshots

No screenshots are included in the repository yet. Add sanitized captures here when available; do not include credentials, tokens, local paths, private email addresses, or real clinical content.

- **Dashboard:** screenshot placeholder — capture the workflow overview.
- **Agent execution:** screenshot placeholder — capture provider and fallback metadata.
- **Human review:** screenshot placeholder — show a pending review state with fictional data only.

## Windows installation and setup

Use Windows PowerShell from the repository root. The project requires 64-bit Python 3.12 or later. FastEmbed's ONNX Runtime may require the current Microsoft Visual C++ v14 x64 Redistributable.

```powershell
py -3.12 -m venv .venv-win
.\.venv-win\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

For synthetic-only use, leave external API credentials unset. The embedding model can require network access once for its initial download. Detailed native-runtime, provider, OAuth, and tracing troubleshooting is in [DEVELOPMENT_NOTES.md](DEVELOPMENT_NOTES.md).

## Configuration and environment variables

Copy `.env.example` to `.env` and set only the integrations you intend to use. `.env` is local configuration and must not be committed.

| Variable | Default or requirement | Purpose |
|---|---|---|
| `SYNTHETIC_ONLY` | `true` | Disable live PubMed retrieval by default. |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | FastEmbed model for synthetic retrieval. |
| `PUBMED_EMAIL` | Optional | Contact address for NCBI E-utilities. |
| `PUBMED_API_KEY` | Optional | NCBI API key. |
| `PUBMED_TIMEOUT_SECONDS` | `30` | PubMed request timeout. |
| `PUBMED_MAX_RETRIES` | `3` | Bounded retries for transient PubMed failures. |
| `GROQ_ENABLED` | `true` | Enable the primary provider when configured. |
| `GROQ_API_KEY` | Unset | Groq credential; never place it in source code. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model for summarization and Critic review. |
| `GROQ_TIMEOUT_SECONDS` / `GROQ_MAX_RETRIES` | `60` / `2` | Bounded Groq request handling. |
| `GEMINI_API_KEY` | Unset | Optional Gemini backup credential. |
| `GEMINI_MODEL` | `gemini-helium` | Gemini backup model. |
| `OPIK_ENABLED` | `false` | Enable optional tracing. |
| `OPIK_API_KEY` / `OPIK_WORKSPACE` | Unset | Opik credentials and workspace when tracing is enabled. |
| `OPIK_PROJECT_NAME` | `clinical-evidence-intelligence` | Opik project name. |
| `GMAIL_CREDENTIALS_PATH` / `GMAIL_TOKEN_PATH` | Unset | Local OAuth file locations for explicitly approved delivery. |
| `WORKFLOW_CHECKPOINT_PATH` | `data/workflow_checkpoints.sqlite` | Local workflow checkpoint store. |
| `DELIVERY_LEDGER_PATH` | `data/delivery_audit.sqlite` | Local delivery audit store. |

## Run the Streamlit application

From the activated Windows virtual environment:

```powershell
$env:SYNTHETIC_ONLY = 'true'
$env:GROQ_ENABLED = 'false'
$env:OPIK_ENABLED = 'false'
python -m streamlit run frontend/app.py
```

Choose **Synthetic only** to start with the fictional dataset. The application pauses at Human Review; it does not send email unless a person explicitly approves the exact prepared content.

## Automated tests and evaluation

Run the offline test suite and deterministic synthetic evaluation from the project root:

```powershell
python -m pytest -q
python -m clinical_evidence.evaluation
```

The latest full offline suite result was **212 passed, 2 skipped**. The two skipped tests are opt-in integration checks. The evaluation uses fictional records only and does not make live provider calls.

## Evaluation results

The versioned evaluation (`v1`) covers eight synthetic records. The latest run reported:

| Metric or check | Result |
|---|---:|
| Eligibility accuracy | `1.0` |
| Include precision | `1.0` |
| Include recall | `1.0` |
| Citation validation | `3/3` |
| Source separation | Valid |
| Supported summary accepted by Critic | Yes |
| Deliberately unsupported claim detected | Yes |

These are results on a small, fictional, labeled dataset. They are not clinical-performance metrics and do not establish clinical effectiveness.

In the latest mixed-source submission run, retrieval returned **20 PubMed records** and **8 synthetic records**. Screening included **zero PubMed studies** and **three synthetic studies**. The report therefore contained only synthetic evidence; it must not be described as a PubMed finding. The workflow reached human review with approval pending and delivery not sent.

## Security and human-in-the-loop safeguards

- API keys, OAuth credentials, tokens, local databases, and environment files are excluded from Git. Keep credentials in local environment configuration or an appropriate secret store.
- LLM output is untrusted until it passes schema, source, citation, and business-rule validation. Deterministic fallback is reported as fallback, not as live AI success.
- Original records and citation IDs are preserved; unsupported or invalid model output is not accepted.
- Eligibility is deterministic. Human approval is required before Gmail delivery, and approval is bound to the reviewed content hash.
- This demonstration has not been validated for clinical use, regulated workflows, or production deployment.

## Limitations and future improvements

- The synthetic dataset is small and fictional; the latest mixed-source run included no PubMed studies.
- The evaluation labels cover eligibility, not retrieval relevance. The vector similarity threshold has not been calibrated against relevance judgments.
- Synthetic indexes are rebuilt in memory for workflow runs; persisted-index support is not integrated into application startup.
- Local SQLite checkpoint and delivery stores are intended for a single-user demonstration, not multi-user production operation.
- Future work could expand expert-reviewed evaluation data, assess retrieval relevance, integrate managed persistence, and validate the workflow with suitable real studies and domain experts.

## AI coding assistance disclosure

AI coding assistants were used for planning, implementation support, debugging, and review. A human reviewed the resulting work and ran the documented checks. AI assistance does not replace independent verification, clinical expertise, or human approval.
