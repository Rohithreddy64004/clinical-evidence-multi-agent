# Development Notes

## Milestone 2

### Implemented
- Created the approved `src/clinical_evidence` package foundation.
- Added Pydantic domain models and strict source-category validation.
- Added environment-backed Pydantic Settings with synthetic-only defaults.
- Added structured JSON logging, custom application exceptions and pytest configuration.
- Added initial README setup instructions and secret-exclusion rules.

### Decisions
- Pydantic 2 strict models reject unknown fields.
- Synthetic and PubMed records are represented separately and validated against their source category.
- No external integration is initialized during Milestone 2.
- API keys remain `SecretStr` values and are never rendered in model output or logs.

### Tests
- Command: `.venv\Scripts\python.exe -m pytest`
- Result: 15 tests passed in 2.41 seconds.
- Covered: all enum values, evidence source invariants, screening status requirements,
  report source separation, approval and delivery fields, workflow defaults, synthetic-only
  settings, environment overrides, invalid configuration and logging setup.
- Initial invocation through `.venv\Scripts\pytest.exe` was blocked by Windows application
  control. Running pytest through `python -m pytest` succeeded.

### Remaining limitations
- RAG, PubMed, agents, LangGraph, Gmail and Opik are not implemented yet.

## Milestone 3

### Implemented
- Copied the exact supplied synthetic dataset into `data/synthetic_clinical_abstracts.json`
  without changing its bytes. SHA-256:
  `01D69E16BBB6FC0BD6EF25E5491C94739EACC55B1DC6CDCA9CA8D6818B7310E5`.
- Added dataset validation for all records SYN001-SYN008.
- Added Sentence Transformers embeddings and a persistent FAISS index.
- Added relevance filtering and deduplicated synthetic-only retrieval.

### Remaining limitations
- Real-model retrieval quality depends on downloading the Sentence Transformers model.
- Windows Application Control blocked the FAISS native DLL during validation, so the
  fallback NumPy cosine search was implemented and tested. Real FAISS persistence will
  be used automatically when the DLL is permitted.
- PubMed and agents are not implemented yet.

### Tests
- Command: `.venv\Scripts\python.exe -m pytest`
- Result: 23 tests passed in 2.22 seconds.
- RAG tests validate the exact dataset hash, all eight SYN records, original abstract
  text preservation, relevant retrieval, empty results, persistence/reload, and
  synthetic-only separation.

## Milestone 4

### Implemented
- Added a separate PubMed E-utilities client for ESearch and EFetch.
- Added PubMed metadata fields to `EvidenceRecord`.
- Added timeout, transient retry, permanent error, and authentication handling.
- Added synthetic-only request blocking.
- Added mocked HTTP tests for successful, empty, malformed, timeout, and retry cases.

### Separation decision
Synthetic evidence continues to come only from the validated JSON and synthetic vector
store. PubMed evidence uses distinct `EvidenceSource.pubmed` records and is never added
to the synthetic index.

### Tests
- Run through `.venv\Scripts\python.exe -m pytest`.
- Real PubMed calls are not included in the standard suite.
- Live PubMed verification remains untested because no real network call was made in
  this milestone.

## Milestone 5

### Implemented
- Added separate search, eligibility, summarizer, and critic agent modules.
- Added criterion-level screening assessments and deterministic evidence extraction.
- Added deterministic source summaries and citations.
- Added controlled mock and no-network agent tests.
- Added separate summarizer and critic prompt files.

### Decisions
- Eligibility does not depend on an LLM; explicit rules decide exclusion and inclusion.
- Missing sample size or clinical details become NEEDS_REVIEW, never guessed values.
- Summaries use original abstracts only and never pool unlike outcomes.
- The critic checks included IDs, citations, sample sizes, source categories, and certainty language.

### Tests
- Command: `.venv\Scripts\python.exe -m pytest`
- Synthetic eligibility is asserted as SYN001/SYN002/SYN008 include,
  SYN004/SYN005/SYN006/SYN007 exclude, and SYN003 needs review.
- Result: 51 tests passed in 2.67 seconds.

## Milestone 6

### Implemented
- Added LangGraph workflow orchestration for search, eligibility, summarization, critic,
  revision, completed, and failed states.
- Extended `WorkflowState` with workflow status and execution errors.
- Added one bounded revision attempt and explicit conditional routing.
- Added tests for successful, retried, persistent failure, search failure, empty retrieval,
  invalid output, synthetic-only mode, and source separation.

### Graph decision
The graph returns a Pydantic `WorkflowState` after execution. Internal graph-only fields
are filtered before return so strict public state remains validated. External credentials
are not required for synthetic-only workflow tests.

### Tests
- Command: `.venv\Scripts\python.exe -m pytest`
- Result: 59 tests passed in 6.38 seconds.

## Milestone 7

### Implemented
- Added a durable SQLite LangGraph checkpointer with stable thread IDs and
  interrupt/resume approval.
- Added reviewable email drafts containing recipient, subject, summary, evidence table,
  citations and limitations.
- Added approve, reject and request-changes decisions. Every decision is audited; a
  revised draft receives a new content hash and needs fresh approval.
- Added a Gmail OAuth service using only the Gmail send scope.
- Added a persistent SQLite delivery ledger with idempotency protection and uncertain
  delivery reconciliation.
- Added mocked Gmail tests for exact content, OAuth failure, API errors, duplicate
  sends, uncertain results, rejection, revisions and checkpoint restart.
- Updated Git exclusions and documented Google Cloud/Gmail manual setup.

### Architecture and safety
- The graph checkpoint stores an approval pause between processes. Resume uses the
  stable thread ID supplied at run start.
- Gmail service construction is lazy until after an explicit hash-matching approval.
- OAuth uses exactly the Gmail send scope; saved tokens with broader or unverifiable
  scope sets are rejected and must be reauthorized.
- Delivery is keyed by the SHA-256 hash of exact recipient, subject and body. Existing
  `sending`, `uncertain`, `failed`, or `sent` entries are never blindly retried.
- An uncertain send requires an operator to check Gmail and reconcile the persistent
  ledger and graph state.
- OAuth client JSON, token JSON and SQLite state are local-only and ignored by Git.

### Tests
- Command: `.venv\Scripts\python.exe -m pytest`
- Result: 79 tests passed in 5.75 seconds.
- Coverage includes approval pause/restart, explicit approve/reject, request changes,
  per-field hash invalidation, exact email contents, duplicate delivery prevention,
  Gmail API/OAuth failures, uncertain result reconciliation, and fail-closed workflow
  handling for partial retrieval errors and eligibility output that tries to include an
  excluded study.

### Remaining limitations
- Live OAuth and real Gmail delivery were not performed.
- SQLite persistence is suitable for local development only; no multi-user concurrency,
  deployment hardening, or production-readiness claim is made.

## Milestone 8

### Implemented
- Added optional tracing through the official Opik Python SDK. `OPIK_ENABLED` defaults
  to false; missing credentials or an Opik initialization/write error leaves workflow
  execution available without tracing.
- Added the `opik>=1.9,<2` dependency; the environment resolved Opik SDK 1.11.14.
- Added one workflow trace linked to the persisted LangGraph thread and trace ID. Node
  spans cover retrieval, eligibility, summarization, critique, revision, email
  preparation, human-review pause/resume, and Gmail delivery. Synthetic RAG and PubMed
  retrieval use separate nested spans.
- Added explicit metadata filtering. Traces can include workflow/evidence IDs, source
  type and counts, status, duration, retry/failure counts, revision count, critic
  outcome, approval decision, delivery status, and exception class. They exclude
  research-question text, abstracts, email content, credentials, API keys, and OAuth
  token values.
- Added a deterministic evaluator for the supplied synthetic records, with expected
  labels explicitly versioned in `data/evaluation/eligibility_labels_v1.json`.
- Documented optional Opik setup, trace contents/privacy, trace inspection, evaluation
  usage, and limitations in the README.

### Architecture decisions
- Opik calls live in a separate observability adapter. Workflow orchestration calls
  that adapter; agents do not import the Opik SDK. Search uses a generic observer hook
  solely to make the two actual retrieval operations distinct spans.
- The workflow checkpoint stores Opik's trace ID and start time so a review pause can
  be resumed later and update the same trace. Trace IDs are opaque and safe to retain
  with the checkpoint.
- Traces use an explicit metadata allowlist rather than sending Pydantic models,
  exceptions, queries, report text, or email drafts.
- Evaluation remains local and deterministic. It does not require or upload to Opik.
- The expected labels describe only fictional test records and do not establish
  clinical effectiveness.

### Evaluation and tests
- Evaluation command: `python -m clinical_evidence.evaluation`
- Evaluation result: 8 fictional records; eligibility accuracy 1.0, include precision
  1.0, include recall 1.0, citation validation 3/3 (1.0), source separation valid,
  supported summary passed critic, and the critic detected the deliberately unsupported
  claim.
- Full test command: `.venv\Scripts\python.exe -m pytest`
- Full test result: 91 passed in 9.21 seconds.
- No live Opik account, PubMed API, or Gmail credentials are required by the standard
  tests.

### Manual Opik demonstration
1. Sign in to Comet and create an API key; note the workspace name.
2. Set `OPIK_ENABLED=true`, `OPIK_API_KEY`, `OPIK_WORKSPACE`, and
   `OPIK_PROJECT_NAME` in a local `.env` file.
3. Run a synthetic-only workflow. It pauses for review and does not send an email.
4. Open the configured project in Opik and inspect the
   `clinical-evidence-workflow` trace and its retrieval/agent spans.
5. To observe resumed approval and Gmail spans, resume only after reviewing the exact
   email and only if a real Gmail demonstration is intended.

### Remaining limitations
- Opik connectivity was not verified using a real account. The default-disabled
  configuration and mocked SDK behavior are tested locally.
- Synchronous SDK span writes can add latency when tracing is enabled. Opik write
  failures are intentionally non-fatal and may result in incomplete observability.
- SQLite checkpointing and local trace correlation are development/demo mechanisms,
  not a production deployment architecture.

## Groq LLM integration

### Implemented
- Added Groq configuration backed by Pydantic Settings, including `SecretStr` API-key
  handling, model, timeout, enable flag, and a bounded retry limit.
- Added a Groq SDK adapter using JSON-schema mode for supported models and JSON mode
  otherwise, with Pydantic validation, timeout configuration, exponential backoff for
  transient errors, and no retry for authentication or permanent request failures.
- Integrated optional Groq summarization and semantic criticism. Eligibility and the
  final deterministic critic checks remain unchanged in authority.
- Summarizer output must preserve the included evidence set and table values; generated
  statements and conflicting-findings entries carry evidence IDs and exact excerpts
  checked against source abstracts. Invalid or unavailable Groq output produces a
  marked deterministic fallback.
- Added provider/model/status/duration/retry/failure/fallback metadata to the agent
  outputs and Opik's metadata allowlist. No report text, abstract text, email content,
  or credentials are sent to Opik.
- Removed unused OpenAI and Anthropic API-key settings after verifying they had no
  runtime integration. Their only prior references were configuration, an example
  environment entry, and the settings test.

### Decisions and limitations
- `openai/gpt-oss-120b` is the configured default model. Groq's model and structured
  output documentation list it as supporting JSON-schema output. The client requests
  best-effort JSON-schema mode (`strict: false`) and Pydantic validates every response.
- A fallback is explicitly tagged and does not skip deterministic Critic validation or
  human approval. Groq output remains a model-generated interpretation, not verified
  evidence.
- The project sends included abstracts to Groq for summarization and semantic review.
  Review data is not included in Opik traces.
- Live Groq access was not used during implementation or tests.

### Tests and manual verification
- The standard test suite disables live Groq calls globally and uses mocked SDK
  responses for provider behavior.
- Run all tests with `.venv\Scripts\python.exe -m pytest`.
- Final full-suite result: 115 passed in 10.58 seconds. `pip check` reported no broken
  requirements; the installed Groq SDK is 0.37.1.
- For manual live verification, set `GROQ_ENABLED=true`, `GROQ_API_KEY`,
  `GROQ_MODEL`, `GROQ_TIMEOUT_SECONDS`, and `GROQ_MAX_RETRIES` in local `.env`, then
  run the Groq verification snippet in the README. Check both agent execution metadata
  objects for `provider_status="success"`. This does not send email.

## Final integration audit

### Changes made
- The deterministic Critic now treats a missing limitations disclosure as a blocking
  issue, rather than reporting it while approving the report.
- Eligibility no longer treats randomization alone as proof of a randomized controlled
  trial. A control/comparator must be stated; otherwise the study needs review.
  Explicitly non-randomized designs are excluded.
- If semantic criticism is unavailable for a Groq-generated summary, Critic now fails
  closed. Deterministic summaries still use the deterministic Critic when Groq is
  unavailable.
- Removed a machine-specific Downloads path from the dataset integrity test. It now
  validates the in-project supplied dataset against its recorded SHA-256 digest.
- Corrected the workflow example to supply the required recipient and stop at human
  review; updated the stale Gmail OAuth setup comment.

### Audit evidence and limitations
- Official Groq model documentation lists `openai/gpt-oss-120b` and JSON-schema output
  support. Account-level access and quota were not verified with credentials.
- Workspace diagnostics reported no errors; remaining diagnostics were warnings for
  unused parameters/imports and a deprecated context-manager annotation. `compileall`
  passed. Ruff, mypy, pyright, and black are not installed in the project environment.
- No live PubMed or Gmail requests were made. I did not inspect `.env` or local
  checkpoint contents; the test suite disables Groq and uses mocked external clients.
  The workspace has no Git metadata, so a Git diff review was unavailable.
- A bounded source/config/docs scan found no API-key or OAuth-token-shaped strings.
- Eligibility and deterministic summary extraction remain heuristic and are validated
  against the eight fictional records only; these tests do not establish clinical
  accuracy or production readiness.
- The default Sentence Transformers embedding path failed on this Windows machine
  because Application Control blocked Torch's `_C` DLL. The graph was therefore
  exercised end-to-end using the actual `SyntheticVectorStore` and dataset with a
  deterministic test embedding provider. Running the default embedding path on a
  machine that permits the required Torch DLL remains a manual verification item.

### Verification
- Full suite: `python -m pytest` — **119 passed**.
- Dependency consistency: `python -m pip check` — **no broken requirements**.
- Evaluation: 8 fictional records; eligibility accuracy 1.0, include precision 1.0,
  include recall 1.0, citation validation 3/3, source separation valid, and the critic
  detected the deliberately unsupported claim.
- Synthetic-only graph: reached `awaiting_approval`, retrieved 8 synthetic records and
  0 PubMed records, produced the expected include/exclude/review labels, passed Critic,
  and left delivery `not_sent`. No real email was sent.

## Final readiness follow-up

### Groq model configuration
- Changed the source default, `.env.example`, README setup and configuration test to
  `openai/gpt-oss-120b`. The existing Groq client already includes this model in its
  JSON-schema-capable model list and sends best-effort JSON Schema (`strict: false`);
  local Pydantic, evidence-ID, exact-excerpt, and deterministic-table checks remain
  unchanged.
- Updated the mocked Groq tests to assert the model ID and schema request. Current
  official Groq model and structured-output documentation lists this model and
  JSON-schema support. This does not establish access for the configured account.
- Loaded `Settings()` without printing secrets: effective model is
  `openai/gpt-oss-120b`, Groq key presence is true, and `SYNTHETIC_ONLY=true`. The local
  `.env` was not edited. Opik was also locally enabled with key and workspace values
  configured; those values were not displayed. Presence is not authentication proof.

### Evaluation isolation correction
- Found that the documented offline evaluator created agents with default `Settings()`,
  which reads `.env` and could enable Groq. Two evaluator invocations before the fix
  ran while local Groq was enabled and may have attempted synthetic-data requests.
  Their outputs did not retain provider metadata, so they cannot be treated as
  authenticated provider verification. No patient data, PubMed request, email, or
  Opik trace was part of the evaluation.
- The evaluator now constructs explicit synthetic-only settings with Groq and Opik
  disabled and `_env_file=None`. A regression test enables dummy environment
  credentials and makes any Groq client generation call fail, proving evaluation
  remains local and offline.

### Embedding environment investigation
- Observed environment: Python 3.12.10 64-bit Windows, Torch 2.16.0
  (`cp312-win_amd64`), Sentence Transformers 3.4.1, Transformers 4.57.6.
  Declared Python compatibility is consistent across the installed packages.
- Loading the real default Sentence Transformers model failed at Torch import with
  `ImportError: DLL load failed while importing _C: An Application Control policy
  has blocked this file.` Windows Code Integrity Operational logs included matching
  event ID 3077 entries. No policy bypass or embedding substitution was made.
- WSL2 is installed but its Python 3.14 environment lacks the model/runtime packages
  and cached model. A separate Python 3.12 WSL2/Linux setup is recommended but remains
  unverified. The successful workflow test uses its existing fake store and is not
  proof that the real embedding model loads.

### Provider verification and privacy
- Groq authentication and account-specific model access were not established. The
  possible pre-fix evaluator requests above did not record success/failure metadata.
- A real Opik authentication check or trace was not performed. Opik trace content and
  account connectivity therefore remain unverified; mocked observability tests pass.
- No Gmail delivery or live PubMed request was made. Credentials and token contents
  were not printed, and `.env` was not modified.
- README documents the new default, local setup, trace privacy, known embedding
  limitation, provider-verification caveat, and AI coding assistance disclosure.

### Current verification
- Full suite: `.venv\Scripts\python.exe -m pytest -q` — **119 passed in 15.25s**.
- Dependency consistency: `.venv\Scripts\python.exe -m pip check` — **no broken
  requirements**.
- Syntax compilation: `.venv\Scripts\python.exe -m compileall -q src tests` — passed.
- Synthetic approval-pause workflow:
  `.venv\Scripts\python.exe -m pytest -q tests\test_workflow.py::test_successful_synthetic_end_to_end_workflow`
  — **1 passed in 7.23s**; it stopped at `awaiting_approval` and did not deliver.
- Isolated evaluation: `python -m clinical_evidence.evaluation` — 8 fictional records;
  eligibility accuracy 1.0, include precision 1.0, include recall 1.0, citation
  validation 3/3 (1.0), source separation valid, supported summary approved, and
  unsupported claim detected. This run explicitly disables external providers.
- Workspace Pylance diagnostics contained warnings only (unused parameters/imports
  and one deprecated context-manager annotation); no errors were returned. No Ruff,
  mypy, or Pyright configuration is defined in `pyproject.toml`.

## FastEmbed migration and final verification

This section supersedes the earlier Sentence Transformers/WSL-not-verified notes above.

### Changes
- Replaced the default Sentence Transformers provider with FastEmbed CPU embeddings
  using ONNX Runtime. The model remains configurable and defaults to
  `BAAI/bge-small-en-v1.5`.
- Added document and query embedding, consistent text trimming, L2 normalization, and
  validation for empty input, dimensions, non-finite vectors, and zero norms.
- Removed Sentence Transformers from the project dependency manifest. The installed
  Windows virtual environment may still contain old packages left from the previous
  environment; they are no longer project requirements or used by the source code.
- Added persisted-index compatibility metadata for provider, model, dimension,
  FastEmbed version, backend, and original-record fingerprint. Legacy or incompatible
  indexes fail with an explicit rebuild error. The workflow currently builds an
  in-memory index; persistence methods are not connected to workflow startup.
- Fixed FastEmbed import error classification so a missing package is distinguished
  from an ONNX/runtime dependency import failure.
- Added tests for FastEmbed provider behavior, vector validation, initialization
  failure, index metadata, and explicit rebuild behavior.
- The original synthetic abstracts were not edited. Their SHA-256 integrity check
  remains part of `tests/test_synthetic_rag.py`.

### Embedding runtime investigation and actual model test
- Windows Python was 3.12.10, FastEmbed was 0.10.0, and ONNX Runtime was tested at
  1.32.0 and 1.23.2. With 1.32.0, importing ONNX Runtime terminated Python with
  access violation `0xc0000005` in `C:\Windows\System32\MSVCP140.dll` version
  14.26.28720.3. Version 1.23.2 instead reported a DLL initialization failure.
- Under the previous embedding stack, the installed Torch 2.16.0 `cp312` wheel and
  Sentence Transformers 3.4.1 were Python-3.12-compatible; Code Integrity event 3077
  identified `torch_python.dll` as blocked. This confirms the previous Torch failure
  was an execution-policy issue rather than a declared Python/Torch version mismatch.
- Windows Code Integrity Operational logs showed a policy block for the old
  `torch_python.dll`; no corresponding ONNX Runtime block was present. The ONNX
  failure's underlying Windows runtime cause remains undetermined. No policy was
  bypassed or changed.
- Verified the actual application `FastEmbedEmbeddingProvider` in WSL2 Ubuntu,
  Python 3.14.4, FastEmbed 0.10.0, ONNX Runtime 1.32.0, CPU provider, and
  `BAAI/bge-small-en-v1.5`. Model download and initialization succeeded; one document
  vector had shape `(1, 384)`, one query vector had shape `(384,)`, all values were
  finite, and both vectors had norm 1.0.
- Real retrieval scores for four fictional topic queries ranged from 0.7171 to
  0.9238; all eight supplied records were retrieved for each query at top-k 8.
  The current 0.35 threshold was therefore not useful as a discriminator on these
  examples. The evaluation labels are eligibility labels, not retrieval-relevance
  judgments, so no defensible relevance-calibrated threshold can be selected. The
  threshold remains an explicitly unvalidated candidate gate; eligibility remains the
  deterministic authority for synthesis.
- Saved and reloaded a temporary real-model index outside the project. Its metadata
  recorded provider `fastembed`, model `BAAI/bge-small-en-v1.5`, dimension `384`,
  FastEmbed version `0.10.0`, and the NumPy backend; the reloaded index returned all
  eight records. The temporary index was removed afterward.
- Ran the real FastEmbed `SearchAgent` -> deterministic `EligibilityAgent` ->
  deterministic `SummarizerAgent` -> deterministic `CriticAgent` pipeline against the
  eight-record dataset. It returned the expected decisions (SYN001/2/8 include,
  SYN003 needs review, SYN004/5/6/7 exclude), and only SYN001/2/8 entered the evidence
  table. The deterministic Critic approved the supported report. Groq and Opik were
  explicitly disabled.
- Ran the actual LangGraph workflow in the same WSL environment through the approval
  interrupt with real FastEmbed retrieval and a delivery guard that would fail if
  invoked. Result: `awaiting_approval`, approval `pending`, delivery `not_sent`,
  eight synthetic records, evidence table SYN001/2/8, and zero delivery calls. The
  workflow was not resumed.

### External integrations and safety checks
- Loaded local Settings without displaying secret values. `SYNTHETIC_ONLY=true`, the
  configured Groq model is `openai/gpt-oss-120b`, and local Groq/Opik key fields and
  Opik workspace are configured. These presence checks do not prove authentication.
- Current public Groq documentation lists `openai/gpt-oss-120b` as a production model
  and supports strict structured outputs for it. Local schema checks select strict
  output for the required-only Critic schema and best-effort JSON Schema for the
  optional/defaulted summary schema. This is documentation/schema verification, not a
  live request or proof of account-specific model availability.
- No live Groq inference or Opik trace was attempted. Authenticated requests would
  transmit configured credentials to third-party services; the credentials were not
  sent. Groq structured-output request selection and response validation remain
  covered by mocked tests only. Opik trace appearance/completeness remains unverified.
- Explicitly ran this PowerShell command with the test's `_env_file=None` settings and
  no PubMed API key:
  `$env:RUN_LIVE_PUBMED='true'; & '.\.venv\Scripts\python.exe' -m pytest -q tests\integration\test_pubmed_live.py`.
  ESearch/EFetch integration: **1 passed in 5.20s**. Separate failure-path tests use
  mocked HTTP responses.
- Gmail credentials and token files exist. The token loaded locally and its saved
  scope list is exactly `gmail.send`, but the access token is expired. It was not
  refreshed because refresh requires an external OAuth request. The service constructor
  initialized against a temporary ledger; no Gmail API service was built, no approval
  resumed, and no send method was called. Gmail rejection, hash validation,
  duplicate-delivery, and uncertain-delivery behavior are covered by mocked tests.
- `.gitignore` excludes `.env`, OAuth credentials/tokens, SQLite ledgers/checkpoints,
  FAISS indexes, and NumPy vector files. The actual `.env`, credentials, and token
  contents were not printed or modified.

### Latest verification results
- Full suite: `.venv\Scripts\python.exe -m pytest -q` — **133 passed, 1 skipped in
  16.88s** on the final run. The skipped case is the opt-in live PubMed test; it passed
  separately as noted above.
- Dependency consistency: `.venv\Scripts\python.exe -m pip check` — **No broken
  requirements found**.
- Syntax compilation: `.venv\Scripts\python.exe -m compileall -q src tests` — passed.
- Pylance workspace diagnostics: no errors; remaining findings are warnings for
  unused test parameters/imports and the existing deprecated context-manager typing
  annotation. Ruff, mypy, and Pyright are not configured/installed.
- Actual FastEmbed model, real synthetic RAG, deterministic screening/summarization/
  Critic, and approval-pause workflow were verified in WSL as detailed above.
- Groq live inference and Opik trace: not verified. Gmail token: locally loaded and
  scope-checked but expired; no refresh or delivery. Git diff review: unavailable
  because this workspace has no Git metadata.

## Windows-only FastEmbed runtime verification

The final supported setup is Windows PowerShell with CPython 3.12 and `.venv-win`.
WSL/Linux instructions were removed from the main README; earlier Linux experiments
above are historical and are not part of the supported setup.

- FastEmbed `0.10.0` and ONNX Runtime `1.32.0` initially terminated during native
  initialization on Windows with access violation `0xc0000005`. The installed x64
  Microsoft Visual C++ v14 runtime was `14.26.28720.03`.
- Updated the official Microsoft x64 v14 runtime to `14.52.37025.00`. After that
  system update, ONNX Runtime and FastEmbed imported successfully, loaded
  `BAAI/bge-small-en-v1.5`, and generated finite, normalized 384-dimensional document
  and query embeddings. No Python dependencies or project credentials were changed.
- Verified synthetic vector-store retrieval returned all eight synthetic records using
  the existing FAISS backend. The existing NumPy fallback and vector normalization
  behavior were not changed.
- Added `tests/integration/test_fastembed_windows.py`, an opt-in Windows integration
  test for actual model initialization and document/query inference.
- Ran a synthetic-only workflow with Groq disabled and a delivery guard; it stopped at
  `awaiting_approval` with approval `pending` and delivery `not_sent`. The workflow
  was closed to flush Opik. It was not resumed, and no Gmail method or email send was
  invoked. The live trace was visible in the configured Opik project; its eligibility
  span metadata was present, though the span name was absent in the API response.
- Focused tests: **20 passed**. Opt-in Windows FastEmbed integration test: **1 passed**.
  Full suite: **134 passed, 2 skipped**.
- Final checks after the runtime update: `.venv-win` `pip check` reported no broken
  requirements; `compileall` passed. The main README contains no WSL, Linux, Ubuntu,
  apt, or Linux virtual-environment setup instructions.

## Submission stabilization — 2026-12-20

### Critic payload and evidence accuracy
- Inspected the persisted failed PubMed workflow without displaying source text. It
  contained 28 retrieved records (20 PubMed and 8 synthetic), 3 included records, and
  a 64,222-byte Critic user payload because the semantic request carried every
  retrieved abstract. Only 1,406 source-text characters belonged to included records.
- Updated the Critic to send the full report/evidence table and every eligibility
  decision, but source records only for included IDs. Deterministic local checks still
  receive all retrieved records, and the provider response is validated against the
  included source IDs. The equivalent persisted-run payload was 5,476 bytes.
- A live mixed-source run exposed a duration extraction defect: the age-range upper
  bound in SYN001 was read as follow-up duration. Duration extraction now requires
  explicit temporal/follow-up context. The summarizer prompt also asks for
  source-supported limitations when studies materially differ, without permitting
  invented differences.

### Verification
- Focused Critic tests: **8 passed, 36 deselected**.
- Focused provider-chain tests: **11 passed**.
- Frontend tests: **16 passed**.
- Duration/summarizer tests: **2 passed, 14 deselected**.
- Full offline suite: **212 passed, 2 skipped** (opt-in Windows FastEmbed and live
  PubMed integration tests).
- `compileall`: passed. `.venv-win` `pip check`: no broken requirements.
- Deterministic synthetic evaluation: 8 records; accuracy, include precision, include
  recall, and citation validation all `1.0`; source separation valid; supported summary
  approved; deliberately unsupported claim detected.

### Live mixed-source workflow (no approval or delivery)
- The first compact-payload run retrieved 20 PubMed and 8 synthetic records. Groq
  summarization succeeded; Groq Critic was rate-limited and Gemini returned a valid
  structured response. Critic found the duration misread and an incomplete limitations
  discussion. The bounded revision did not satisfy Critic, so the workflow failed
  closed before human review. This is evidence that Gemini responded successfully, not
  that it approved that report.
- After the duration and prompt corrections, a second fresh workflow reached
  `awaiting_approval`: 3 synthetic records were included, 1 synthetic record needed
  review, 4 synthetic records were excluded; of 20 PubMed records, 16 needed review
  and 4 were excluded. No PubMed record was eligible. The three evidence-table rows
  were synthetic, source-separated, and their citations resolved to original records.
- Groq Summarizer and Critic both returned validated successful responses on the final
  workflow; Critic approved. Approval remains `pending`; delivery is `not_sent`, and
  a blocking delivery stub recorded zero delivery calls. No Gmail method, approval,
  or resume was invoked.
- Final workflow ID: `submission-fc923c0ce32d4060b77ac0b468e30bf2`. Opik was disabled
  for both live submission runs, so neither created a new trace.
- The final run demonstrates a functioning workflow but contains no included PubMed
  evidence. Report synthetic evidence explicitly as fictional; do not describe it as
  clinical findings.
