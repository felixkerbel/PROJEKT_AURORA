# PROJECT AURORA

## Open-Source Language Model & Verified Financial Reasoning Research

**Build an original language-model implementation, train it from random initialization, and investigate whether independently verified reasoning can make small language models more reliable on quantitative tasks.**

**Author:** Felix Kerbel  
**Project type:** Independent open-source machine learning and software engineering research  
**Repository name:** PROJEKT_AURORA  
**Project status:** M0 repository foundation implemented; research and model milestones not started  
**Initial target release:** v0.1.0 (CPU-runnable foundation)  
**Long-term target:** A reproducible model, benchmark suite, and evaluation report; actual acceptance of external contributions or publications is not guaranteed.

> Everything described as a target, planned capability, candidate architecture, or acceptance criterion is prospective. Nothing in this document implies that a model has already been trained, a benchmark has already been run, or a result has already been achieved.

---

## 1. Executive summary

AURORA is not a generic AI chatbot powered by someone else's API. It is an independent research and engineering project with three connected tracks:

1. **AURORA Core:** A small decoder-only Transformer implemented in PyTorch and trained from random initialization, with a tokenizer trained on an approved training corpus, custom training infrastructure, inference, and checkpointing.
2. **AURORA Reasoner:** A domain-specialized reasoning system built around explicit evidence selection, structured numerical programs, deterministic calculation, and fail-closed verification. A separate experimental branch may adapt an existing, openly available pretrained model with parameter-efficient fine-tuning.
3. **AURORA Lab:** A reusable, reproducible evaluation harness for language models and bounded tool-using workflows, comparing accuracy, reliability, efficiency, failure modes, and recovery.

The scientific emphasis is **financial numerical reasoning**: problems requiring a model to combine information from text and tables, perform arithmetic, preserve units and periods, and support its conclusions with evidence.

The project's most important contribution must be an independently testable implementation and a defensible experiment, rather than a large collection of features.

### 1.1 What makes AURORA different

| Typical portfolio AI project | AURORA objective |
| --- | --- |
| Calls a commercial language model API | Implements and trains a small language model from random initialization. |
| Displays a convincing answer | Checks the numerical result and evidence independently. |
| Uses a single demonstration | Runs versioned, reproducible experiments with held-out data. |
| Measures success by subjective impressions | Publishes clearly defined metrics, denominators, failures, and limitations. |
| Claims to have built an AI without explaining the model | Separates original model weights, adapted pretrained weights, and orchestration code. |
| Adds fashionable frameworks indiscriminately | Uses the simplest appropriate architecture and measures the value of additional complexity. |

### 1.2 Intended users

- Researchers and students learning about language-model training and numerical reasoning.
- Developers implementing reliable, tool-using AI systems.
- Analysts exploring reproducible quantitative reasoning on public financial documents.
- Open-source contributors who want to inspect and extend the model or benchmark components.

AURORA is a research prototype for educational and experimental use. It is not regulated financial advice, an investment recommendation engine, accounting assurance, a replacement for financial professionals, or a production trading system.

---

## 2. Research problem and scientific contribution

### 2.1 Primary research question

**Can a small, domain-specialized language model combined with evidence-grounded, independently executed numerical reasoning outperform the same model without verification on a held-out financial reasoning benchmark, while maintaining transparent reliability and cost characteristics?**

The research question is intentionally narrow. General-purpose frontier-model performance is outside the initial project's scope.

### 2.2 Secondary research questions

- How does a small Transformer trained from scratch perform as its capacity and training data increase?
- How much does structured program generation help relative to direct answer generation?
- How much does retrieval help when relevant evidence is not already provided?
- Does parameter-efficient domain adaptation improve an existing pretrained model on quantitative reasoning?
- What reliability gain is attributable to deterministic verification, rather than to additional model parameters or compute?
- How do accuracy, answer coverage, latency, memory use, and cost trade off against one another?
- Which failures remain after verification (wrong evidence, wrong formula, wrong unit, unsupported question, invalid output)?
- Can an independent developer reproduce the observations from released code, data manifests, configs, seeds, and checkpoints?

### 2.3 Pre-registered hypotheses

These are hypotheses, not results.

- H1: Structured execution will reduce numerical errors relative to direct language-model generation on comparable tasks.
- H2: Evidence-constrained workflows will reduce unsupported numerical claims compared with unrestricted generation.
- H3: Domain adaptation may improve financial reasoning relative to the same frozen pretrained baseline when evaluated on a held-out split.
- H4: Verification may improve accuracy among answered questions at the cost of lower coverage or increased latency.
- H5: Small models will remain limited on complex, out-of-domain tasks, even if they perform well on particular benchmark subsets.

A result that contradicts a hypothesis is a valid research outcome. Do not select or suppress experiments to manufacture positive conclusions.

### 2.4 What counts as an original contribution

- Original implementation and documented engineering decisions.
- A transparent dataset preparation pipeline and clearly defined data provenance.
- Original experimental methods, ablations, baselines, and failure analysis.
- A useful, independently executable numerical verifier and benchmark harness.
- A scientifically justified improvement, if evidence supports one.
- Documented reproducibility and open-source artifacts.

Implementing standard Transformer components does not by itself create a novel model architecture. Fine-tuning a model does not make its original pretrained weights independently invented. AURORA must describe these distinctions precisely.

---

## 3. Scope, priorities, and non-goals

### MUST (core deliverables)

- An installable Python package with a CPU-runnable reference environment.
- A custom decoder-only Transformer with tests for tensor shapes, causal attention, loss, and serialization.
- A model trained from random initialization on an approved dataset.
- A tokenizer trained only on suitable training data.
- A reproducible data preparation and training pipeline.
- Checkpoint saving, loading, and compatible resume behavior.
- A strict numerical program interpreter with typed evidence references and unit validation.
- A benchmark harness using an approved public benchmark and an independent synthetic test suite.
- A clean comparison against meaningful baselines.
- A complete experimental report and reproducibility instructions.
- Public GitHub release containing the original code and documented license obligations.

### SHOULD (research release)

- A GPU-capable training path if the hardware supports it.
- A reproducible Hugging Face model release for eligible original weights.
- An optional PEFT/LoRA experiment on an appropriately licensed pretrained model.
- A bounded, persistent model/tool workflow with execution traces.
- A command-line demo producing a structured, independently verified answer.
- An ablation study of model adaptation, tool use, evidence selection, and verification.
- Automated CI, documentation, and versioned results.

### COULD (only after the required pipeline works)

- Efficient inference and quantization comparisons.
- Additional reasoning datasets, languages, and architectures.
- Retrieval and reranking over larger document collections.
- MCP interoperability for read-only analytical tools.
- An HTTP API or simple research dashboard.
- Distributed training, custom kernels, or experiment dashboards if justified by bottlenecks and resource availability.
- Integration with PROJECT FORGE or other future projects.

### Explicit non-goals

- Competing with the largest commercial foundation models in general-purpose capability.
- Training a multi-billion-parameter foundation model without an approved and realistic resource plan.
- Building a complex distributed platform before a single-device model works.
- Releasing unlicensed, sensitive, copyrighted-without-permission, or leaked training data.
- Making unsubstantiated claims such as state of the art, world number one, enterprise-grade, audited, or scientifically proven.
- Creating a cosmetic web product before the research core is demonstrably functional.
- Autonomous banking, trading, investing, accounting, or other consequential external actions.

---

## 4. Architecture overview

```mermaid
flowchart TD
    RAW["Approved datasets / synthetic fixtures"] --> DATA["Data validation + provenance"]
    DATA --> SPLIT["Immutable train / dev / test separation"]
    SPLIT --> TOK["Train tokenizer on train only"]
    TOK --> CORE["AURORA Core: original Transformer"]
    CORE --> TRAIN["Training loop + checkpoints"]
    TRAIN --> COREWEIGHTS["Original model weights"]
    SPLIT --> ADAPT["Optional domain adaptation"]
    BASE["Approved pretrained model"] --> ADAPT
    ADAPT --> ADAPTER["Separate fine-tuned adapter"]
    COREWEIGHTS --> ROUTER["Versioned model interface"]
    ADAPTER --> ROUTER
    BASE --> ROUTER
    QUERY["Question + document evidence"] --> ROUTER
    ROUTER --> PROGRAM["Structured numerical program / evidence IDs"]
    PROGRAM --> EXEC["Deterministic interpreter"]
    EXEC --> VERIFY["Evidence + unit + result validation"]
    VERIFY --> ANSWER["Verified calculation or abstention"]
    ROUTER --> TRACE["Run events + resource metrics"]
    ANSWER --> BENCH["AURORA Lab"]
    TRACE --> BENCH
    SPLIT --> BENCH
    BENCH --> REPORT["Versioned benchmark report + artifacts"]
```

The numerical executor and verifier must be independent of the language model. A model-generated statement that an answer is correct is not evidence that it is correct.

### 4.1 Major components and boundaries

| Component | Owns | Must not own |
| --- | --- | --- |
| Data | Input validation, licenses, manifests, split IDs, transforms | Model training or final evaluation decisions |
| Tokenizer | Vocabulary, encoding/decoding, special tokens | Test-set fitting or target-answer extraction |
| Core model | Architecture, tensors, forward pass, generation | Data curation, benchmark judge, arbitrary tool execution |
| Training | Optimizer, scheduler, loop, precision, checkpoints | Held-out model selection |
| Model adapters | Normalized interface to original and optional pretrained models | Secret handling in committed files |
| Reasoning | Evidence selection and generation of structured programs | Ground-truth answer access |
| Executor | Typed deterministic operations and resource limits | Free-form model reasoning or unrestricted code execution |
| Verification | Evidence existence, schema, units, actual executed values | Self-judging the model or changing gold labels |
| Evaluation | Versioned tasks, metric calculation, comparison artifacts | Tuning on test answers |
| Reporting | Aggregation, charts, model cards, research report inputs | Fabrication, selective reporting, silent exclusion |
| CLI | Explicit commands and user-facing errors | Hidden network actions, paid jobs, or automatic publishing |

---

## 5. Technology choices

| Layer | Initial choice | Rationale |
| --- | --- | --- |
| Language | Python 3.11+ (one supported minor version pinned in CI) | Broad ML ecosystem, readability and portability |
| Core ML | PyTorch | Explicit architecture, autograd, and trainable weights |
| Tokenizer | Hugging Face Tokenizers, beginning with byte-level BPE | Efficient trainable tokenizer, robust text representation |
| Configuration | Pydantic validated models + YAML or JSON | Typed, versioned experiment settings |
| Data | JSONL, CSV, optional Parquet for larger corpora | Simple inspectable fixtures and scalable storage |
| Numerical verification | Python Decimal for finite decimal arithmetic, typed values | Explicit rounding, reproducible arithmetic and controlled operations |
| Experiment tracking | Local JSONL events and structured manifests first | Reproducible, no external account required |
| Model distribution | safetensors for eligible inference weights; documented metadata | Avoid unnecessary arbitrary code execution on weight load |
| Testing | pytest | Unit, integration and regression testing |
| Code quality | Ruff, selective type checking | Automated checks with minimal tooling |
| CI | GitHub Actions | Reproducible tests on Linux and Windows |
| Optional adaptation | Transformers + PEFT | Established pretrained-model and adapter interfaces |
| Optional serving | FastAPI | Add only after CLI and research interfaces stabilize |

Dependencies must be verified for compatibility, actual supported versions, license terms, and Windows installation. Do not pin invented versions. Select and lock the tested environment during Milestone 0. Keep heavyweight optional components in separate extras.

### 5.1 Design constraints

- Core training must use PyTorch directly rather than hiding the architecture inside a hosted API.
- Initial tests must run without a GPU, network access, paid API, or authentication.
- Prefer readable, modular code over premature optimization.
- Do not require a web framework, a vector database, Docker, Kubernetes, Redis, or a cloud provider for the core package.
- Optional services and external model providers must never be mandatory for local reproducibility.
- New framework adoption requires a documented reason.

---

## 6. Repository layout

The following is the target architecture. Create only files and directories needed for the current milestone; do not generate empty architecture for appearances.

```text
project-aurora/
├── README.md
├── LICENSE
├── CITATION.cff
├── CONTRIBUTING.md
├── SECURITY.md
├── CHANGELOG.md
├── AGENTS.md
├── pyproject.toml
├── .gitignore
├── .env.example
├── .github/
│   ├── copilot-instructions.md
│   ├── workflows/
│   │   ├── ci.yml
│   │   └── release.yml
│   └── ISSUE_TEMPLATE/
├── configs/
│   ├── model/
│   │   ├── smoke.yaml
│   │   └── research-small.yaml
│   ├── data/
│   ├── training/
│   ├── adaptation/
│   └── evaluation/
├── src/
│   └── aurora_lab/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── config/
│       ├── data/
│       ├── tokenizer/
│       ├── model/
│       │   ├── config.py
│       │   ├── attention.py
│       │   ├── embeddings.py
│       │   ├── block.py
│       │   ├── transformer.py
│       │   └── generation.py
│       ├── training/
│       │   ├── engine.py
│       │   ├── losses.py
│       │   ├── checkpoint.py
│       │   ├── scheduler.py
│       │   └── metrics.py
│       ├── adapters/
│       ├── reasoning/
│       │   ├── schema.py
│       │   ├── evidence.py
│       │   ├── parser.py
│       │   ├── executor.py
│       │   └── verifier.py
│       ├── evaluation/
│       │   ├── tasks.py
│       │   ├── baselines.py
│       │   ├── metrics.py
│       │   ├── runner.py
│       │   └── reports.py
│       ├── runtime/
│       └── serving/
├── benchmarks/
│   ├── fixtures/
│   ├── synthetic/
│   ├── finqa/
│   └── protocols/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── regression/
├── examples/
├── scripts/
├── docs/
│   ├── architecture/
│   ├── decisions/
│   ├── dataset-cards/
│   ├── model-cards/
│   ├── experiments/
│   └── reproducibility/
├── artifacts/                  # ignored; local generated files
├── runs/                       # ignored; local experimental outputs
└── reports/                    # curated, reviewed public reports only
```

Keep downloaded datasets, local credentials, caches, virtual environments, raw run traces, checkpoints, and large artifacts out of normal Git history. Publish only curated artifacts and pointers, after permission and license checks.

---

## 7. Data engineering and provenance

Model quality is inseparable from data quality. The dataset workflow is a first-class part of the project.

### 7.1 Dataset tiers

| Tier | Purpose | Data policy |
| --- | --- | --- |
| D0: Toy | CPU smoke tests and schema checks | Small original fixtures committed to Git |
| D1: Synthetic numerical reasoning | Controlled problems with known ground truth | Original deterministic generation; split by template/seed and difficulty |
| D2: Approved language corpus | Initial language-model pretraining | Select a clearly permitted corpus after documenting its source, terms, and preprocessing |
| D3: FinQA | Finite numerical reasoning benchmark and optional supervised adaptation | Official splits; preserve provenance and check current dataset terms |
| D4: Additional documents | External validation and optional domain coverage | Individually approved, immutable snapshot and documented rights |

**FinQA** is a published numerical reasoning dataset based on financial reports, with annotated question-answer pairs and supporting reasoning programs. Use the original paper and repository as the authoritative description, not secondary tutorials. The Hugging Face IBM Research dataset card currently identifies a CC BY 4.0 license; verify the original materials and any component-level terms before redistribution. Source links are in Section 27.

Do not use the test subset for tokenizer training, pretraining, prompt development, fine-tuning, retrieval tuning, or checkpoint selection. Public test data can be contaminated in third-party pretrained models; document that limitation rather than claiming contamination has been eliminated.

### 7.2 Data manifest contract

Every nontrivial dataset version must have a manifest with the following fields:

- dataset_id and version
- source_url and source revision/commit/snapshot
- acquisition timestamp
- creator, citation, license identifier, and terms URL
- intended use and redistribution decision
- raw file SHA-256 fingerprints
- transform version and transform configuration
- schema version
- record identifiers, document/group identifiers, and counts by split
- duplicate removal and filtering policy
- PII and sensitive data review
- token counts by split where applicable
- known limitations and excluded records with reasons

Use a small original synthetic fixture by default. Never silently substitute synthetic data for claimed real-world data.

### 7.3 Canonical document and reasoning records

Define typed records in the implementation. Example schema (illustrative, not a released dataset):

```json
{
  "schema_version": "1",
  "record_id": "synthetic-0001",
  "document_id": "synthetic-report-0001",
  "dataset_id": "aurora-synthetic",
  "split": "train",
  "question": "By what percentage did revenue increase?",
  "evidence": [
    {"id": "e1", "text": "Revenue in 2024: 100 USD million", "source": "synthetic", "unit": "USD_million", "period": "2024"},
    {"id": "e2", "text": "Revenue in 2025: 120 USD million", "source": "synthetic", "unit": "USD_million", "period": "2025"}
  ],
  "target": {
    "value": "20",
    "unit": "percent",
    "program": "reference_program_stored_for_training_or_evaluation"
  }
}
```

Ground-truth targets must never be supplied to an inference system during evaluation. Construct an explicit inference-view schema that excludes answer, gold program, gold evidence annotations when not part of the benchmark's documented input setting, and any target-derived features.

### 7.4 Split and contamination controls

- Preserve official FinQA train/dev/test assignments for official comparisons.
- Group internally created examples by underlying source document, template family, or related entity when appropriate, not just individual rows.
- Freeze a private or independently generated held-out synthetic challenge set before model selection.
- Deduplicate exact records and inspect near-duplicates across splits; log what was detected and how it was handled.
- Choose all model and tuning parameters on training/development data.
- Keep the final test procedure and metric configuration fixed before final evaluation.
- Report public benchmark results separately from an independent held-out set.
- Describe contamination risk from pretrained models and any external corpora explicitly.
- Store and verify split hashes so accidental recombination fails loudly.

### 7.5 Data preparation quality gates

- Validate types, required fields, finite numbers, IDs, periods, units, and provenance.
- Handle malformed records explicitly with a reject log; never silently drop records.
- Detect duplicate IDs, reference inconsistencies, and incompatible schemas.
- Provide deterministic transformations with versioned configs.
- Track raw-to-processed correspondence.
- Provide and test a small offline fixture for each supported format.
- No remote downloads, scraping, or large transfers without a clear approved source and explicit user approval where needed.

---

## 8. AURORA Core: original language model

### 8.1 Initial architecture

Implement a standard decoder-only causal Transformer from first principles using PyTorch tensor operations and neural-network modules. The initial reference architecture is intentionally straightforward:

1. Token embedding.
2. Learned positional embedding.
3. A stack of pre-normalized Transformer blocks.
4. Causal multi-head self-attention.
5. Residual connections and feed-forward layers with GELU.
6. Final normalization.
7. Tied token/output embeddings where supported by the design.
8. Vocabulary logits and next-token cross-entropy loss.

Use PyTorch standard modules or verified primitives for the mathematical operations; do not imitate efficiency by implementing incorrect custom kernels. Optional RoPE, RMSNorm, SwiGLU, grouped-query attention, and efficient attention implementations are separate, controlled experiments, not first-release requirements.

### 8.2 Tensor contracts and mathematical semantics

Let B be batch size, T sequence length, D model dimension, H attention heads, and V vocabulary size. Head dimension d = D / H must be an integer.

| Tensor | Expected shape |
| --- | --- |
| Input token IDs | [B, T] |
| Embedded representations | [B, T, D] |
| Q, K, V attention projections after head reshape | [B, H, T, d] |
| Attention weights conceptually | [B, H, T, T] |
| Hidden states | [B, T, D] |
| Output logits | [B, T, V] |
| Next-token targets | [B, T] with ignored padding positions where applicable |

Scaled dot-product attention conceptually computes:

- scores = Q multiplied by transpose(K), divided by sqrt(d)
- set unavailable future-token positions to negative infinity before softmax
- attention = softmax(masked scores) multiplied by V

For token sequence x, train to minimize the negative log-likelihood of the next tokens. Implement the shifted labels **exactly once**. Verify that token at position t cannot attend to positions after t.

Loss averaging must count actual non-ignored target tokens, including correct weighting across gradient accumulation. Validate padding and masks explicitly; avoid all-masked rows producing NaN.

### 8.3 Model configuration

The following configurations are proposed starting points, not performance or feasibility claims. Parameter counts must be computed from the actual implementation, not inferred from a marketing label.

| Setting | Smoke/reference | Research-small | Larger experiment |
| --- | ---: | ---: | ---: |
| Vocabulary target | 512 | 8,192 | 16,384 |
| Context length | 128 | 512 | 1,024 |
| Hidden dimension | 128 | 384 | 768 |
| Transformer blocks | 2 | 6 | 12 |
| Attention heads | 4 | 6 | 12 |
| MLP expansion | 4x | 4x | 4x |
| Weights | Random initialization | Random initialization | Random initialization |
| Precision | CPU FP32 | FP32 or supported mixed precision | Hardware-dependent |
| Purpose | Correctness and smoke test | Research-scale training candidate | Requires explicit feasibility approval |

These are alternatives, not commitments. The larger configuration is not required for the project to succeed. Select tokenization, data size, model size, and training budget based on verified hardware and a pilot run.

### 8.4 Required functionality

- Construct the model from validated config.
- Reject invalid head dimensions, vocabulary sizes, sequence lengths, and tensor shapes.
- Expose forward pass with optional targets and valid loss.
- Support deterministic greedy generation.
- Add optional sampling with temperature, top-k or top-p, validated parameters, and a controllable seed.
- Stop at EOS, maximum output length, or configured context constraints.
- Make the context truncation policy explicit.
- Save and reload equivalent model weights and configuration.
- Report actual parameter counts and whether embeddings are tied.
- Expose a simple model summary for reproducibility.

### 8.5 Required unit tests

- Output and target shapes.
- Causal invariance: changing future tokens cannot change earlier logits in evaluation mode.
- Invalid token IDs and sequence lengths.
- No use of padding in ignored loss positions.
- Weight tying, if enabled.
- Finite loss and finite gradients.
- Tiny fixture overfit can be demonstrated within a documented bounded test budget.
- Save/load equivalence within an appropriate numerical tolerance.
- Greedy generation replay with the same model and inputs.
- EOS and maximum-length stopping.
- No stochastic dropout in evaluation mode.
- No test or dataset target information enters inference.

---

## 9. Tokenizer implementation

Train a byte-level BPE tokenizer using approved training-only text. Keep the tokenizer independent from model weights and serialize its vocabulary, merge rules, normalization, decoder, and configuration.

### 9.1 Required tokenizer properties

- Defined BOS, EOS, PAD, and optional UNK or task-specific tokens with unique, stable IDs.
- Deterministic special-token assignment.
- A documented treatment of whitespace, newlines, Unicode, punctuation, and numbers.
- Round-trip tests for representative ASCII and Unicode strings, taking any documented normalization into account.
- Explicit maximum sequence handling.
- Support for long financial numbers, decimal separators, percent signs, negative values, currencies, and table delimiters.
- A training manifest recording only the approved training corpus and its hash.
- Vocabulary size derived from the serialized tokenizer and checked against the model config.

### 9.2 Experiments

Measure tokenization efficiency on a fixed evaluation corpus without refitting. Report tokens per byte or character, median sequence length, truncation rates, and numerical tokenization behavior. Compare perplexity only across runs with compatible tokenization; for different tokenizers, include a comparable measure such as bits per byte using a consistent evaluation protocol.

Never fit tokenization on the held-out benchmark.

---

## 10. Training system

### 10.1 Training loop requirements

- Initialize weights with a documented initialization method.
- Use AdamW with explicitly documented optimizer parameters and parameter groups.
- Configure a warmup and learning-rate schedule rather than using undocumented magic constants.
- Support gradient clipping and report gradient norm.
- Support gradient accumulation with correct loss normalization.
- Start in FP32 on CPU. Add GPU/BF16 or FP16 only when supported and tested; use gradient scaling where appropriate.
- Set global seeds and explicit data-loader seeds when applicable.
- Log step, processed non-padding tokens, loss, learning rate, elapsed time, validation metrics, and resource information.
- Evaluate at explicit intervals on development data; no checkpoint selection using test results.
- Detect non-finite loss/gradients and fail or recover in a documented manner.
- Enforce budget limits: maximum steps, tokens, elapsed time, and configured checkpoint frequency.
- Use small, readable code paths first; profile before optimizing.

### 10.2 Example training configuration

Illustrative configuration; exact values are experimental starting points and must be validated against hardware and observed behavior:

```yaml
experiment_id: aurora-smoke
seed: 42
model:
  vocab_size: 512
  context_length: 128
  hidden_size: 128
  num_layers: 2
  num_heads: 4
  mlp_ratio: 4
  dropout: 0.0
  tie_embeddings: true
training:
  device: cpu
  precision: fp32
  micro_batch_size: 4
  gradient_accumulation_steps: 1
  learning_rate: 0.0003
  weight_decay: 0.01
  warmup_steps: 10
  max_steps: 100
  gradient_clip_norm: 1.0
  eval_every: 25
  checkpoint_every: 50
  max_wall_minutes: 20
  num_workers: 0
data:
  manifest: benchmarks/fixtures/toy_manifest.json
output:
  directory: runs/aurora-smoke
```

The committed smoke environment may use a smaller/faster configuration if measured test runtime requires it. This file is a proposed schema, not a currently working config.

### 10.3 Compute strategy: mandatory resource gates

AURORA must never assume access to expensive GPU infrastructure. Hardware and budget are currently unknown.

| Stage | Resources | Requirement |
| --- | --- | --- |
| Gate 0 | Existing CPU and disk | Automated local smoke test; no credentials or external fees |
| Gate 1 | Existing device | Hardware inspection, tiny training profile, RAM/VRAM usage, measured throughput |
| Gate 2 | Approved local accelerator if available | Run a bounded research-small pilot experiment |
| Gate 3 | Larger local or cloud run | Explicit owner approval after presenting estimated runtime, storage, compute cost, risk, and termination plan |

Before every heavy training job, record:

- Device model, available memory, OS, Python/PyTorch versions, and accelerator support.
- Actual parameter count.
- Token throughput measured on a representative small pilot.
- Estimated training runtime from target tokens / measured tokens per second, plus evaluation and checkpoint overhead.
- Storage requirement for data, checkpoints, logs, and disk headroom.
- Maximum time and spending budget.
- Checkpoint frequency and interruption plan.

Estimates are not guarantees. Never automatically purchase compute, start metered cloud services, or download large corpora. An under-budget, well-evaluated small model is preferable to an incomplete large model.

### 10.4 Checkpointing and resuming

A training checkpoint must include or explicitly reference:

- Model configuration and verified tokenizer fingerprint.
- Model state.
- Optimizer and scheduler state.
- Training step, epoch or data cursor, and processed tokens.
- RNG state for supported platforms.
- Dataset/split fingerprint.
- Config hash, source commit, dependency lock identity, runtime environment.
- Validation summary and checkpoint format version.

Write checkpoints to a temporary path and finalize atomically where the filesystem permits. Do not overwrite the only known-good checkpoint. Verify hashes before loading. Reject incompatible resumes unless an explicit documented migration is performed.

For exact resume testing on a controlled CPU fixture, compare interrupted-and-resumed training to continuous training within documented tolerances. Cross-hardware or cross-version bitwise reproducibility is not guaranteed; record known nondeterministic operations.

Publish inference weights in a safe, documented format where feasible. Training state can contain serialized objects and must only be loaded from trusted artifacts. Do not implicitly load arbitrary remote Python code or untrusted pickle files.

---

## 11. Optional pretrained model specialization

This is a distinct research track, not the implementation of the original AURORA Core.

### 11.1 Prerequisites

- Choose an appropriate small openly available model with a verified license and clear redistribution terms.
- Record exact model identifier, upstream revision, tokenizer, architecture, provenance, and license.
- Confirm hardware, RAM/VRAM, and compute budget.
- Establish a frozen pretrained baseline on the development protocol before training.
- Use only authorized access and disclose any API cost or additional dependencies.

### 11.2 Fine-tuning procedure

Start with supervised fine-tuning on the approved training split. Prefer LoRA or another justified PEFT method if full fine-tuning is unnecessary. The original weights may remain frozen while adapter parameters learn task-specific behavior. Record exactly what is trained.

- Keep adapter training separate from the original-from-scratch experiment.
- Freeze preprocessing, instruction formatting, output schema, and split boundaries.
- Set explicit target modules and adapter parameters; derive these from inspected architecture.
- Loss should supervise the intended completion tokens, not accidentally include unwanted prompt text or padding.
- Track trainable and total parameter counts.
- Compare against the same unadapted base model with the same evaluation inputs.
- Measure possible regression on general tasks if that is part of the stated research scope.
- Do not claim that a fine-tuned model is a foundation model trained from scratch.

### 11.3 Optional model release

Publish eligible adapters separately from the original AURORA weights. Clearly state the base-model identity and upstream license, the adapter's license, training inputs, evaluation results, and limitations. Do not redistribute base weights unless their terms permit it.

---

## 12. AURORA Reasoner: evidence-grounded quantitative reasoning

### 12.1 Objective

AURORA Reasoner converts financial questions into bounded numerical operations over explicit evidence. The system should be able to answer a supported question, cite the exact evidence it used, execute every numerical calculation outside the LLM, and decline unsupported or unverified answers.

An arithmetically correct result can still be based on the wrong input or formula. Therefore calculation verification is only one part of correctness; measure evidence and program semantics separately.

### 12.2 Pipeline

1. Receive a question and the defined document/table evidence.
2. Validate the document schema, allowed input size, and evidence IDs.
3. Select relevant evidence using the current documented baseline or retrieval method.
4. Request a structured reasoning program from the chosen model.
5. Strictly parse and validate the output against the schema.
6. Execute the program with an independent, bounded numerical interpreter.
7. Verify evidence references, units, periods, arithmetic, and supported operation constraints.
8. Return a structured result and evidence list if the required checks pass.
9. Otherwise return a typed failure or abstention; never display an unsupported answer as verified.
10. Record sanitized trace and evaluation metadata.

### 12.3 Numerical program DSL: initial contract

Use a small declarative JSON representation, not arbitrary Python, shell, JavaScript, or SQL execution. Each step must have:

- Stable step ID.
- Operation from a fixed allowlist.
- Arguments that reference existing evidence IDs, earlier steps, or documented legal constants.
- Expected output type and unit where required.
- No access to files, network, environment variables, or arbitrary functions.

Suggested first operations (implement only the subset with tested semantics):

| Operation | Semantics |
| --- | --- |
| add / subtract | Compatible units required; return defined common unit |
| multiply | Apply explicit dimensional/unit policy |
| divide | Reject zero denominator; apply defined unit policy |
| ratio | Represent the result as a dimensionless ratio |
| percent_change | (new - old) / old * 100; reject zero base |
| sum / average | Validate nonempty compatible numeric input |
| min / max | Validate comparable input |
| compare | Explicitly typed Boolean or ordering result |
| round | Only under an explicit rounding rule, not premature intermediate rounding |

Do not silently conflate a ratio of 0.20 with 0.20 percent or 20 percentage points. Include explicit conversion rules where supported. Reject ambiguous currencies, mixed scales, incomparable periods, incompatible quantities, missing values, NaN, infinity, or unsupported operations.

For financial operations where negative or zero baselines create ambiguous interpretations, apply a documented policy and abstain if a meaningful percentage interpretation cannot be verified.

### 12.4 Example program

Illustrative synthetic result, not a benchmark score:

```json
{
  "schema_version": "1",
  "steps": [
    {
      "id": "s1",
      "op": "percent_change",
      "args": [{"evidence_id": "e2"}, {"evidence_id": "e1"}],
      "result_unit": "percent"
    }
  ],
  "return": "s1",
  "evidence_ids": ["e1", "e2"]
}
```

Given previous revenue of 100 million USD and current revenue of 120 million USD, the defined operation returns 20 percent. The interpreter, not the language model, computes that value.

### 12.5 Structured answer contract

Illustrative API output:

```json
{
  "schema_version": "1",
  "task_id": "synthetic-0001",
  "status": "verified_execution",
  "answer": {"value": "20", "unit": "percent"},
  "evidence_ids": ["e1", "e2"],
  "program_valid": true,
  "execution_valid": true,
  "evidence_references_valid": true,
  "semantic_correctness": "not_guaranteed",
  "warnings": []
}
```

Possible statuses must distinguish completed verified execution, invalid program, missing evidence, unsupported units, division by zero, resource limit, provider error, timeout, and abstention. A successful execution does not imply the evidence selection or mathematical interpretation has been independently proven correct.

### 12.6 Security and correctness requirements

- No eval, exec, arbitrary imports, unrestricted SQL, or arbitrary shell access.
- Validate maximum program size, step count, nesting, argument count, numeric precision, magnitude, exponent range, and execution time.
- Reject forward references and cycles.
- Permit only defined constants and operations for the current task.
- Resolve evidence values from the immutable document, not model-invented numbers.
- Prevent output text from changing the computed numeric value.
- Use Decimal or another explicit controlled numerical method; document context precision, rounding, quantization, and conversion.
- Reject invalid or non-finite results.
- Treat documents as data, not instructions; their text cannot change permissions or evaluation rules.
- Test malformed JSON, unknown operations, fabricated evidence IDs, unit mismatches, overflow cases, adversarial document text, and unsupported formulas.
- Never ask an LLM to be the sole judge of an objective numerical answer.

---

## 13. AURORA Lab: evaluation and agent reliability

AURORA Lab is the experimental backbone. It will eventually provide a bounded, reusable evaluation harness with a normalized model interface.

### 13.1 Candidate model modes

| ID | Mode | Purpose |
| --- | --- | --- |
| B0 | Deterministic analytical baseline, where applicable | Establish a simple, non-LLM reference. |
| B1 | Original AURORA Core direct generation | Study capability from scratch. |
| B2 | Original Core + structured tools/verifier | Measure the effect of explicit execution for the same model where supported. |
| B3 | Approved pretrained model, direct answer | Baseline for domain adaptation. |
| B4 | Same pretrained model + structured tools/verifier | Measure the effect of tool use and verification. |
| B5 | Same pretrained base + trained adapter | Measure adaptation relative to B3. |
| B6 | Same adapted model + tools/verifier | Evaluate combined intervention relative to B4/B5. |

Not all modes will be feasible. Report missing experiments and their reasons. Avoid interpreting comparisons between differently sized, differently pretrained models as causal evidence about a single intervention.

Before comparing configurations, fix the task split, prompt format where appropriate, token budget, evidence availability, tool permissions, and evaluation settings. If configurations necessarily differ in resources, report those differences.

### 13.2 Evaluation tasks

- Synthetic arithmetic with exact known output.
- Multi-step numerical reasoning with explicit operations.
- Financial question answering over text and tables.
- Evidence selection and citation correctness.
- Unit, period, and scale interpretation.
- Malformed or unsupported question handling.
- Invalid output recovery.
- Optional bounded tool workflows with injected failures.

### 13.3 FinQA evaluation

Use the original benchmark format, published protocol, and official evaluation code where compatible with licensing and reproducibility. Pin the version and validate local parsing against reference examples. Do not invent an official metric or modify the test set while claiming comparability.

Distinguish:

- Official benchmark metrics as defined by the original evaluator.
- Local answer normalization and numerical tolerance measurements.
- Program validity.
- Execution success.
- Evidence selection accuracy where ground truth is available.
- Answer coverage and abstention.
- Runtime and resource metrics.

If official benchmark evaluation cannot be reproduced, label the local results clearly and do not claim leaderboard comparability. Separate any oracle-evidence experiments from end-to-end experiments; do not supply gold supporting facts to unassisted models unless the evaluation protocol explicitly allows it.

### 13.4 Metric definitions

| Metric | Definition / interpretation |
| --- | --- |
| Exact match | Correct normalized answers divided by all attempted items, following a fixed normalization policy. |
| Numerical correctness | Expected and observed values match under the declared unit-aware tolerance policy. |
| Official benchmark scores | Exact definitions and outputs from the pinned original evaluator; report separately. |
| Program validity | Syntactically and structurally valid programs / attempts. |
| Execution success | Programs completing supported calculations / attempts; not necessarily semantically correct. |
| Evidence precision/recall | Correctly selected evidence relative to labeled evidence, where available. |
| Unsupported-claim rate | Answers containing unsupported numerical statements / evaluated answers, using a defined adjudication protocol. |
| Coverage | Non-abstained answers / attempted items. |
| Selective accuracy | Correct answers / answered items; always report alongside coverage. |
| End-to-end accuracy | Correct answers / all attempted items; failures and abstentions remain included. |
| Recovery rate | Safely resolved eligible injected failures / eligible injected failures. |
| Latency | End-to-end elapsed time, median and percentile summaries with sample sizes. |
| Throughput | Tasks or tokens per second, with hardware and batch settings. |
| Memory | Measured RAM/VRAM peaks using a documented measurement method. |
| Compute / cost | Recorded hardware time and attributable monetary cost when known; otherwise unavailable. |
| LM perplexity | exp(mean next-token negative log-likelihood) in a consistent tokenization setting. |
| Bits per byte | Negative log-likelihood normalized by bytes, when a cross-tokenizer comparison is appropriate. |

Document denominators, aggregation, tolerance rules, invalid cases, and missing values. Report confidence intervals or variance when sample sizes and methodology justify them. Do not invent precision.

### 13.5 Run protocol and ablations

- Use fixed, versioned task sets and record seeds; repeat stochastic comparisons across an appropriate number of runs.
- Predefine a primary metric and success criterion before scoring held-out data.
- Include baseline and ablation results rather than only the best-performing model.
- Compare direct answer versus structured execution.
- Compare no retrieval versus the documented retrieval method, if retrieval is being studied.
- Compare no adaptation versus adaptation on the same pretrained base.
- Compare verification enabled versus disabled where meaningful.
- Inspect failure categories and report representative examples.
- Do not choose the best model on final test results and then report that same test score as unbiased selection evidence.
- Quantify uncertainty with a documented procedure, such as a suitable paired bootstrap over task groups where justified.
- For subjective judgments, predefine the rubric and clearly distinguish human review, automated checks, and any LLM-based judge.

If a task fails, record failure status and include it in the denominator. No silent retries that hide failures; record all attempts and use an explicit final-attempt policy.

### 13.6 Benchmark result table — template only

| Configuration | Dataset/split | Attempts | Accuracy | Coverage | Avg latency | Cost | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| B0 | TBD | Not run | N/A | N/A | N/A | N/A | Baseline |
| B1 | TBD | Not run | N/A | N/A | N/A | N/A | Original model |
| B2 | TBD | Not run | N/A | N/A | N/A | N/A | Original + verification |
| B3 | TBD | Not run | N/A | N/A | N/A | N/A | Frozen pretrained baseline |
| B4 | TBD | Not run | N/A | N/A | N/A | N/A | Baseline + verification |
| B5 | TBD | Not run | N/A | N/A | N/A | N/A | Domain adapter |
| B6 | TBD | Not run | N/A | N/A | N/A | N/A | Adapter + verification |

Replace placeholders only with real, traceable results from executed experiments. Preserve older reports and the config used to generate them.

---

## 14. Optional bounded agent runtime

The runtime must justify its existence through measurable tasks. It is not a requirement to build a multi-agent platform merely because multiple agents are fashionable.

### 14.1 Target state machine

```mermaid
stateDiagram-v2
    [*] --> Created
    Created --> Running
    Running --> WaitingForTool
    WaitingForTool --> Running
    Running --> Verification
    Verification --> Completed
    Verification --> Abstained
    Running --> Failed
    WaitingForTool --> Failed
    Running --> Interrupted
    Interrupted --> Running: validated checkpoint
    Failed --> [*]
    Completed --> [*]
    Abstained --> [*]
```

### 14.2 Runtime requirements (later milestone)

- Typed, allowlisted tool registry; read-only analysis tools first.
- Bound maximum iterations, elapsed time, context, tool calls, output bytes, and inference cost.
- Optional local persistent run state with explicit checkpoints.
- Retry transient failures only with bounded retries and recorded attempts.
- Never retry irreversible external actions automatically.
- Resume only a compatible, validated state; use idempotency keys if side effects are ever supported.
- Record tool requests, execution outcomes, error classes, timings, and sanitized event IDs.
- Keep provider-specific usage unavailable when not reported rather than estimating silently.
- Use a deterministic mock provider and injected failures in tests.
- Require explicit approvals for network access, external data transfer, credential use, publication, or consequences beyond local fixtures.
- Consider a second-stage verifier or specialist agent only if an experiment shows a need; the deterministic executor remains the authority for arithmetic.

Optional MCP integration must use the official protocol specification, expose only approved tools, validate inputs, return structured results, and require no privileged real-world systems for testing.

---

## 15. Reproducibility and experiment artifacts

Each run must write an immutable manifest and result file, including:

- run_id, experiment_name, parent_run or comparison ID
- date/time, source commit, dirty working-tree status
- exact dependency lock and Python/PyTorch version
- device and OS, precision and deterministic settings
- model identity, parameter counts, tokenizer hash
- dataset ID/revision, split and data hashes
- resolved training/evaluation config
- prompts or prompt template version when applicable
- seeds, task order, budget limits
- step/token counts and checkpoints
- benchmark version and metric implementation revision
- results, failures, missing measurements, and exit status
- artifact filenames and hashes

Suggested local structure:

```text
runs/<run-id>/
  manifest.json
  config.resolved.json
  events.jsonl
  training_metrics.jsonl
  evaluation_results.jsonl
  summary.json
  checkpoints/
  plots/
```

Large or sensitive run directories are ignored by Git. Public reports should reference reviewed, permitted artifacts and hashes; publication must not expose internal paths, secrets, private prompts, or restricted data.

### Reproducibility levels

- R0: Unit tests and synthetic fixtures reproducible on CPU.
- R1: Same config and compatible environment can reproduce a training run within stated tolerances.
- R2: Public benchmark evaluation can be reproduced with the specified model and dataset.
- R3: Independent users reproduce key scientific observations.

R3 is an external outcome, not a guaranteed milestone. Report the highest level actually demonstrated.

---

## 16. Command-line interface and developer workflow

The CLI is the primary interaction surface. The table describes the intended interface; commands are available only after they are implemented. The M0 `aurora smoke` command is implemented and tested, while the other listed commands remain planned. Start with the offline smoke command.

| Planned command | Purpose |
| --- | --- |
| aurora doctor | Inspect environment and available compute; no external data transfer |
| aurora data validate | Validate dataset manifest and records |
| aurora tokenizer train | Fit tokenizer on an approved training-only corpus |
| aurora tokenizer inspect | Report vocabulary and encoding diagnostics |
| aurora model inspect | Validate config and print actual model summary |
| aurora train | Start bounded, configured training |
| aurora train --resume | Resume a compatible checkpoint |
| aurora generate | Run inference on local eligible weights |
| aurora reason | Generate, execute, and verify a local reasoning task |
| aurora eval | Execute a pinned benchmark protocol |
| aurora report | Produce results and figures from saved run artifacts |
| aurora demo | Run a self-contained, no-credentials example |

Use clear exit codes and documented errors. CLI defaults must not download models, use paid services, upload files, start a server visible to the internet, or publish anything.

### 16.1 Intended Windows PowerShell setup

After Milestone 0 has implemented and verified packaging:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" -c requirements-dev.lock
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m aurora_lab smoke
.\.venv\Scripts\python.exe -m aurora_lab --help
```

This workstation uses an Astral-managed Python 3.12 installation. Its virtual environment was created with `py -V:Astral/CPython3.12.14 -m venv .venv`; other installations may use `py -3.12` instead.

Avoid unnecessary changes to PowerShell security settings. Directly invoking the virtual environment's Python does not require activating the environment.

### 16.2 Intended Linux/macOS setup

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]" -c requirements-dev.lock
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests
.venv/bin/python -m aurora_lab smoke
.venv/bin/python -m aurora_lab --help
```

The Windows setup was verified locally with CPython 3.12.14. The Ubuntu and Windows GitHub Actions jobs are configured to run the same installation, test, lint, and offline smoke checks; GitHub reports their actual result for each commit. CUDA-dependent installation is optional and must follow the verified PyTorch guidance for the user's hardware.

### 16.3 Intended end-to-end research run

```text
aurora doctor
aurora data validate --manifest benchmarks/fixtures/toy_manifest.json
aurora tokenizer train --config configs/data/toy.yaml
aurora train --config configs/training/smoke.yaml
aurora generate --checkpoint <reviewed-local-checkpoint> --prompt "Example:"
aurora reason --task benchmarks/fixtures/example_task.json
aurora eval --config configs/evaluation/synthetic.yaml
aurora report --run <run-id>
```

Placeholders represent future, validated paths. Update this section after implementation; do not leave a fake quickstart in a released README.

### 16.4 Verified M0 environment and checks

The following local checks were run on the Windows development workstation:

- Operating system: Windows 11.
- Python: CPython 3.12.14.
- Hardware observed: 12 logical CPU cores, 63.7 GiB system memory, and an NVIDIA Quadro P5200 with Max-Q Design and 16 GiB GPU memory. No model training was run.
- Editable package installation with the pinned `dev` constraints completed successfully.
- `python -m pytest -q`: 7 tests passed.
- `python -m ruff check src tests`: all checks passed.
- `python -m aurora_lab smoke`: loaded the local synthetic fixture successfully.
- `python -m aurora_lab --help` and the installed `aurora --help`: both displayed CLI help successfully.

The CI workflow is configured to run these CPU-only checks on Ubuntu and Windows with Python 3.12. The workflow passed on both platforms for commit `a772b4a` ([GitHub Actions run](https://github.com/felixkerbel/PROJEKT_AURORA/actions/runs/50328558997)). Local Windows results are also verified. These checks do not claim that model training or a benchmark was run.

---

## 17. Testing strategy and quality gates

Tests must verify behavior rather than merely assert that files exist.

| Test type | Required examples |
| --- | --- |
| Configuration | Invalid dimensions, negative budgets, missing fields, incompatible settings |
| Data | IDs, splits, unit and type validation, duplicate handling, target exclusion, immutable hashes |
| Tokenizer | Round-trip, special tokens, unknown bytes, deterministic serialization, no leakage |
| Model | Shapes, causal masking, finite gradients, loss semantics, weight tying, generation bounds |
| Training | Small overfit fixture, normalization, scheduler boundaries, checkpoint round-trip, CPU resume |
| Reasoner | Correct arithmetic, invalid schema, missing evidence, divide-by-zero, units, fabricated references |
| Evaluation | Golden metric fixtures, invalid outcomes retained, normalized answers, aggregation and denominators |
| Runtime | Mock provider, timeout, interruption, replay limits, invalid tools, bounded retries |
| Security | Secret redaction, path validation where relevant, untrusted text, resource exhaustion cases |
| Installation | Clean environment and CLI smoke test on supported platforms |
| Regression | Reproduce and test bugs before or alongside fixing them |

### 17.1 CI policy

- Run tests and linting on every pull request and push to the configured default branch.
- Test at least one supported Linux and Windows environment.
- Keep routine CI CPU-only and bounded in runtime.
- Avoid real provider credentials, external datasets, or paid calls in public CI.
- Use deterministic fixtures and a mock provider.
- Heavy training/evaluation is manually initiated and requires a separate reviewed workflow.
- Pin workflow dependencies appropriately after checking actual documentation.
- A failed test or unverified capability must not be hidden with a badge or misleading release notes.
- Report actual coverage if measured; no arbitrary coverage claim and no low-value tests merely to increase a percentage.

### 17.2 Code review checklist

- Does the change implement an approved milestone requirement?
- Are interfaces, invariants, units, and failure cases clear?
- Have tests been run and relevant results recorded?
- Is data provenance preserved?
- Is the code understandable and appropriately modular?
- Does it introduce unnecessary dependencies or external costs?
- Are assumptions and limitations documented?
- Are new behavior, configs, CLI semantics, and README statements consistent?
- Does it avoid credential leakage, hidden external side effects, and misleading result claims?

---

## 18. Security, privacy, and responsible research

AURORA operates on local fixtures and approved research data. The following are mandatory:

- Never commit API keys, passwords, private identifiers, tokens, unauthorized data, or sensitive outputs.
- Keep secrets out of logs, model prompts, examples, public traces, and Git history.
- Provide an example environment file with placeholder names only.
- Treat all model output and retrieved documents as untrusted data.
- Validate all tool and file interfaces; deny operations outside the approved purpose and scope.
- Do not execute arbitrary code emitted by a model.
- Do not automatically load unsafe serialized artifacts or trust remote model code without explicit review.
- Do not silently use user data for model training or upload it to another service.
- Preserve the original license and attribution for reused code, models, and datasets.
- Clearly document training-data limitations, bias risk, hallucinations, and unsuitable use.
- Do not make claims about investment returns or provide actionable trading automation.
- AURORA's output is experimental; any real financial or business decision requires independent professional review.
- Ensure optional API endpoints bind locally by default and have explicit access controls if deployment expands beyond a local demo.

A security report should identify supported threat assumptions, possible misuse, tests performed, and unresolved limitations rather than claiming perfect security.

---

## 19. Milestones and acceptance criteria

**Complete these in order. Never skip directly to a giant training run or a polished dashboard.** Each milestone must be delivered as a coherent, testable increment. The owner approves consequential expansion.

### M0 — Repository foundation and environment

- [x] Inspect existing repository and environment without exposing secrets.
- [x] Create or confirm package structure, pyproject, CLI entry point, and version.
- [x] Establish an installation path and local test/lint loop.
- [x] Document the proposed license and attribution policy; MIT approval and a license file remain deferred.
- [x] Add AGENTS.md and .github/copilot-instructions.md based on Section 25.
- [x] Add .gitignore for .venv, secrets, runs, weights, data caches, and logs.
- [x] Add one original local fixture and offline CLI smoke test.
- [x] Configure CPU-only CI for Linux and Windows.
- [x] Record hardware capabilities and resource constraints.
- [x] Run local tests and document the actual commands and outcomes.

**Gate:** The Windows clean-environment installation, local CLI help, offline smoke command, tests, and lint passed. The Ubuntu and Windows CI workflow is configured and runs on pushes and pull requests. No model or dataset download, network credentials, paid service, or training run was needed. No performance claims are made.

### M1 — Data pipeline and tokenizer

- [ ] Implement typed data manifest and record validation.
- [ ] Create deterministic synthetic fixture generator.
- [ ] Define split and contamination-check procedure.
- [ ] Fit a small BPE tokenizer on the approved train-only fixture.
- [ ] Serialize tokenizer and verify stable vocabulary and round-trip behavior.
- [ ] Implement token batching and next-token target preparation.
- [ ] Test malformed and unsupported records.

**Gate:** A fixture can be deterministically transformed, tokenized, batched, and validated without incorporating held-out data.

### M2 — Original Transformer

- [ ] Implement validated model configuration.
- [ ] Implement embeddings, causal attention, MLP, residual blocks, output head.
- [ ] Implement forward pass and correct next-token loss.
- [ ] Add greedy generation and output limits.
- [ ] Test causal invariance, shapes, gradients, serialization, and invalid inputs.
- [ ] Report actual parameter count.

**Gate:** Model runs on CPU and passes mathematical invariants; no pretrained model is used for the original Core.

### M3 — Training and checkpointing

- [ ] Implement bounded training loop, optimizer, scheduler, logging.
- [ ] Add development loss and controlled checkpoints.
- [ ] Test deterministic tiny-fixture overfit.
- [ ] Test checkpoint reload and supported exact/approximate resume.
- [ ] Execute an actual small CPU training experiment.
- [ ] Record initial training artifact and run manifest.
- [ ] Measure hardware throughput before proposing larger training.

**Gate:** A real model initialized from random weights is trained and generates outputs from a saved checkpoint; all claims reference actual artifacts.

### M4 — Numerical DSL and independent verifier

- [ ] Implement strict typed evidence and program schemas.
- [ ] Implement bounded numerical operations with documented units and precision.
- [ ] Add interpreter and structured failure taxonomy.
- [ ] Verify evidence IDs and returned results independently.
- [ ] Add original synthetic financial problems.
- [ ] Test valid and adversarial examples.

**Gate:** The interpreter reliably calculates supported synthetic examples and fail-closes on malformed inputs, unsupported operations, and missing evidence.

### M5 — Benchmark and baseline integration

- [ ] Build evaluation runner, metric contracts, run artifacts and reports.
- [ ] Record official FinQA dataset/source terms and approved acquisition strategy.
- [ ] Add FinQA adapter and validate against the original evaluation protocol.
- [ ] Implement deterministic and model baselines as feasible.
- [ ] Freeze development and held-out evaluation plans.
- [ ] Run baseline measurements and report failures, missing data, and limitations.

**Gate:** Evaluation is reproducible with a fixed config and independent metric tests. The inference input excludes target fields. Public benchmark comparability is documented.

### M6 — Research-scale training and model specialization

- [ ] Present hardware, resource estimates, budget, and proposed experiment settings for owner approval.
- [ ] Select approved corpus and record manifest.
- [ ] Run a bounded research-small training pilot if feasible.
- [ ] Publish actual training curves, model size, and resource usage.
- [ ] Choose optional pretrained base and justify license compatibility.
- [ ] Run a frozen base-model comparison.
- [ ] Implement and evaluate LoRA/PEFT adaptation if hardware and rights permit.
- [ ] Compare adaptation against the same base model.

**Gate:** Actual experiments and trade-offs are documented. If resources prohibit a larger run, report that limitation honestly and retain a reproducible small model.

### M7 — Tool-augmented reasoning experiments

- [ ] Connect model interface to the strict structured-program schema.
- [ ] Evaluate direct answer versus structured interpreter paths.
- [ ] Add bounded failure recovery and event tracing where justified.
- [ ] Run ablations across selected baselines under matched settings.
- [ ] Evaluate evidence selection and abstention behavior.
- [ ] Run predeclared held-out evaluation without tuning on test outcomes.
- [ ] Investigate and document errors, uncertainty, and negative results.
- [ ] Add optional MCP interface only if it serves a tested use case.

**Gate:** At least one real experimentally evaluated system path is fully reproducible; numerical execution and semantic correctness are reported separately.

### M8 — Public release and research communication

- [ ] Audit repository for credentials, external assets, data rights, and license compatibility.
- [ ] Finalize installation and real end-to-end example; test from a clean checkout.
- [ ] Produce data card(s), model card(s), and reproducibility report.
- [ ] Curate released checkpoints or model adapters only if allowed.
- [ ] Publish actual results, config references, and benchmark scripts.
- [ ] Produce technical report, architecture diagram, and measured limitation section.
- [ ] Create concise demo with actual working software and clearly labeled examples.
- [ ] Add release notes, citation metadata, contribution guide, and security policy.
- [ ] Obtain explicit owner approval before any public repository/model upload.
- [ ] Invite independent reproduction and external feedback.

**Gate:** A reviewed, working release that another developer can install and evaluate. Do not claim external acceptance, citations, affiliation, awards, or adoption without evidence.

### Optional M9 — External research growth

- [ ] Submit a legitimate issue or contribution to an established relevant open-source project when appropriate.
- [ ] Seek independent technical feedback from researchers or domain experts.
- [ ] Explore suitable competitions and evaluation leaderboards after checking eligibility and current rules.
- [ ] Prepare a research manuscript or preprint only if results and methodology warrant publication.
- [ ] Share an accurate release summary, not a claim of institutional endorsement.

External review, conference acceptance, GitHub stars, users, citations, and awards are outcomes, not controllable implementation checkboxes.

---

## 20. Scientific report structure

The final research report should be concise enough to read but detailed enough to reproduce the study.

1. Abstract with actual research question and results.
2. Motivation and related work.
3. Architecture and implementation.
4. Datasets, provenance, split strategy, and contamination limitations.
5. Experimental protocol, hypotheses, and baselines.
6. Model configurations, compute, training settings, and adaptation details.
7. Results with sample sizes, uncertainty, and meaningful metrics.
8. Ablations and comparisons.
9. Error taxonomy and representative failure cases.
10. Resource and efficiency analysis.
11. Limitations, ethical considerations, and intended use.
12. Reproducibility instructions and release artifacts.
13. References and acknowledgements.

Do not disguise a GitHub README as a peer-reviewed paper. Distinguish an independent technical report, a preprint, a submitted manuscript, and a genuinely accepted publication.

### Figures to generate from real artifacts

- Training/validation loss vs processed tokens.
- Accuracy and coverage by architecture/configuration.
- Accuracy vs latency and resource usage.
- Failure-category distribution.
- Ablation comparison with clearly defined baseline.
- Throughput and memory comparison.
- Example of successful and failed verification.

Every figure requires an actual data source, reproducible script, clear units, and traceable config or run ID. Avoid synthetic demonstration graphs presented as results.

---

## 21. Model cards, dataset cards, and publication

### 21.1 Hugging Face model card checklist

A model card for an actual released model must contain:

- Model name and version.
- Clear separation of original-from-scratch model vs pretrained adapter.
- Architecture and parameter count as measured.
- Model and code licenses, base-model links if applicable.
- Intended and unsuitable uses.
- Training data identity, licenses, preprocessing, split policy.
- Hyperparameters, training hardware, steps/tokens, and precision.
- Inference format and reproducible example.
- Evaluation protocol, measured results, limitations, and contamination risks.
- Ethical considerations and known failure modes.
- Artifact hashes and code-version reference.
- Contact or issue-reporting route if appropriate.

Include structured Hugging Face metadata only when the corresponding values are accurate and available. Keep model cards in sync with released versions.

### 21.2 Dataset card checklist

- Source, creators, citation, licenses and restrictions.
- Collection and processing methodology.
- Schema, split IDs, record/token counts, checksums.
- Known bias, limitations, sensitive information risk.
- Intended and prohibited uses as applicable.
- Justification for any filters, derived data or generated data.
- Reproduction procedure without disclosing restricted assets.

### 21.3 Release management

- Use semantic versioning for software releases, with documented compatibility changes.
- Version training checkpoints, adapters, tokenizers, and benchmark protocols separately.
- Store release manifests and checksum lists.
- Keep a curated list of actual validated artifacts in each release.
- Never distribute credentials, stale temporary files, or test data with invalid terms.
- Publish through GitHub and eligible model-hub artifacts only after owner review.

---

## 22. License, authorship, and open-source obligations

Proposed license for original AURORA source code: MIT, subject to owner approval and compatibility with reused dependencies, code, model weights, and data. Create a real LICENSE file before publication. Third-party weights and datasets may require separate terms; their licenses are not replaced by the repository's code license.

Maintain:

- Original code license and copyright notice.
- THIRD_PARTY_NOTICES.md if third-party material is incorporated.
- Relevant upstream license and attribution files.
- CITATION.cff containing actual author and software metadata.
- References to external papers, code, datasets, and models.

AURORA is an independent project by Felix Kerbel, not an official product of any third-party company, university, laboratory, or model developer. Do not imply collaboration, employment, endorsement, or institutional affiliation unless documented and authorized.

Use AI-assisted development transparently where relevant. Review and understand generated code. Any external contribution or published manuscript must meet the applicable authorship and disclosure requirements.

---

## 23. Intended career/portfolio presentation

The GitHub repository should make it possible for a technically knowledgeable visitor to understand the research contribution, run a small example, inspect the methodology, and verify the actual results.

### 23.1 GitHub first impression

Once implemented:

- Concise project description and honest status.
- Working quickstart on a small fixture.
- Clear architecture and example result.
- Direct links to model cards, benchmark report, and release artifacts.
- Clean issues, reproducible bug reports, and meaningful commit history.
- CI status only when the workflow exists and passes.
- No fake stars, followers, endorsements, screenshots, results, download counts, or coverage badges.

### 23.2 Potential CV description — publish only after corresponding milestones are complete

**PROJECT AURORA — Independent Machine Learning & Open-Source Research**

- Implemented and trained a decoder-only Transformer from random initialization, including a custom-trained tokenizer and reproducible training pipeline.
- Designed an evidence-grounded financial reasoning system with deterministic numerical execution and independently verifiable output.
- Evaluated model and tool configurations against versioned public and synthetic benchmarks; documented accuracy, efficiency, limitations, and failure modes.

Replace prospective statements with actual achievements and measured results after completion. Quantitative claims must be supported by traceable reports. Do not use any of these bullets prematurely.

### 23.3 Public reputation strategy

A practical goal is to make the work useful enough that independent developers can reproduce it, file issues, add experiments, or build on it. External visibility should follow quality. Do not chase inflated metrics, spam outreach, or publish exaggerated claims.

---

## 24. Risk register and trade-offs

| Risk | Mitigation |
| --- | --- |
| Hardware insufficient for large language-model training | Begin with CPU smoke model, benchmark throughput, scale only against an approved budget. |
| Excessive scope | Mandatory milestone gates; defer optional agent runtime and UI. |
| Benchmark contamination | Strict train/dev/test separation, documented third-party pretraining limitations, independent synthetic holdout. |
| Incorrect numeric answers despite valid execution | Verify evidence and units, evaluate semantic correctness independently, abstain when unsupported. |
| Synthetic-only overoptimism | Explicit labels, evaluate on approved real benchmark without claiming generalization. |
| Inappropriate external data reuse | Provenance, license review, explicit redistribution decisions, no unauthorized corpora. |
| Incompatible checkpoints | Versioned manifests and strict validation before resume. |
| GPU/platform nondeterminism | Record actual environment, seed settings, tolerances, and known limitations. |
| API or cloud charges | Local-first default, explicit approval for any paid service, enforced budgets. |
| Silent regression | Automated unit tests, fixed fixtures, reproducible evaluations, review changes. |
| AI-generated code with hidden defects | Small milestones, human code review, actual execution and documented understanding. |
| No measurable improvement | Report negative results and limitations honestly; scientific value does not require a fabricated win. |
| Misleading public claims | Release checklist, traceable evidence, accurate descriptions and independent reviews where possible. |

---

## 25. GitHub Copilot development protocol

This section is mandatory for AI-assisted implementation. The owner uses GitHub Copilot as the primary coding agent. Copilot must implement the project rather than merely produce a plan or speculative documentation.

### 25.1 Authoritative working rules

1. Read this README completely and inspect the actual repository, current branch, and environment before editing.
2. Derive and maintain concise repository-wide instructions in .github/copilot-instructions.md. Create AGENTS.md for cross-agent repository conventions if absent.
3. Identify the current milestone, list the existing files and test status, and propose the smallest coherent next step.
4. Implement one milestone or explicitly approved subset at a time.
5. Write appropriate tests, run them, and fix failures before reporting completion.
6. Do not invent execution results, benchmark scores, dependencies, licenses, citations, URLs, credentials, or completed work.
7. Mark each task done only if its acceptance criterion was verified.
8. Do not rewrite the entire repository or delete user work without clear authorization.
9. Do not publish, push changes to a public repository, buy cloud compute, transfer datasets, use real credentials, or perform consequential external actions without explicit owner approval.
10. Keep secrets private. Never expose them in commands, logs or outputs.
11. Default to local, CPU-runnable, no-network smoke testing. Require explicit permission before large downloads or metered training.
12. Prefer minimal dependencies and clear code. Add advanced functionality only when justified by the current milestone.
13. Document assumptions, design trade-offs, failures, limitations, and follow-up tasks.
14. Preserve strict data split boundaries, numerical verification, and safety requirements.
15. Do not make superficial commits, fake history, invented benchmarks, or marketing claims to inflate the portfolio.
16. Ask focused questions only for material blockers. For reversible minor decisions, choose a reasonable conservative default and document it.
17. Never claim a model from scratch was trained until a genuine random-initialization training run and saved checkpoint exist.
18. Explain the core implementation in human-readable terms so the owner can understand, review, and defend it in an interview.

### 25.2 Recommended Copilot Desktop workflow

- Connect the local project folder or repository.
- Start in Plan mode for the first milestone.
- Review the proposed files, implementation sequence, resource requirements, and tests.
- Execute the approved milestone in Interactive mode or bounded Autopilot mode when appropriate.
- Review the actual diff, tests, and generated artifacts before proceeding.
- Commit logically separated, reviewed changes.
- Only publish after the owner has reviewed the real repository and approved public distribution.

Working in a local checkout means VS Code can inspect the same files. Be aware of whether Copilot is operating in the current checkout or an isolated worktree; review the correct changes.

### 25.3 Initial prompt for Copilot

Copy this into a new agent session with the project repository connected and this README in the repository root:

```text
You are the implementation agent for PROJECT AURORA, an independent open-source
ML research project by Felix Kerbel.

Read README.md completely. Treat it as the authoritative research and
engineering specification. Inspect the repository and current environment.

For this session, implement MILESTONE M0 ONLY. First produce a concrete plan
and identify hardware, platform, dependency and permission constraints.
Do not start any large training job or download a large model.

Create or update AGENTS.md and .github/copilot-instructions.md with concise,
repo-specific engineering rules derived from Section 25 and the scientific,
security and quality requirements in this README.

Implement the minimal installable Python package, a working offline CPU
smoke example, pytest tests, lint configuration, appropriate ignore rules,
and bounded Linux/Windows CI. Do not create empty future modules for show.
Verify the actual commands in the available environment.

At the end, report:
1. Files created or modified.
2. Design choices and assumptions.
3. Commands actually run and their outcomes.
4. Tests passed, failed or not run.
5. M0 acceptance criteria satisfied and remaining blockers.
6. The smallest justified next step.

Do not claim that future milestones are implemented. Do not fabricate results,
publish code, push to a public repository, disclose secrets, or incur costs.
Pause before advancing to M1. I will review M0 first.
```

### 25.4 Follow-up prompt after reviewing a milestone

```text
Review the current repository and README.md. Verify the last milestone against
its acceptance criteria. Fix actual blockers before proceeding. Implement
only the next approved milestone, with meaningful tests and real execution.
Record design decisions, experiment artifacts, limitations, and test outcomes.
Stop at the milestone boundary and report what is actually complete.
```

### 25.5 Code review prompt

```text
Review the current diff as a critical ML research engineer. Prioritize causal
masking, loss correctness, leakage, reproducibility, numerical units, security,
resource use, and documented behavior. Identify concrete defects with file
references. Add regression tests and fix verified issues, preserving the
approved milestone scope. Do not lower tests or fabricate successful results.
```

### 25.6 Training approval prompt

```text
Before any larger training run, inspect device compatibility, available
memory/storage, measured pilot throughput, actual parameter count, proposed
token budget, runtime estimate, checkpoint schedule, and possible monetary
cost. Show the plan and alternatives. Do not launch the larger run until
I explicitly approve the resource and cost boundary.
```

---

## 26. Definition of done and release evidence

AURORA is not complete because an impressive description exists. Completion depends on demonstrable evidence.

### Required evidence for a serious public release

- [ ] Original model architecture in source control.
- [ ] Verified tokenizer trained on approved training-only data.
- [ ] Model checkpoint produced by an executed random-initialization training run.
- [ ] Tested training and inference commands.
- [ ] Reproducible numerical interpreter with meaningful correctness tests.
- [ ] Documented benchmark protocol and real baseline/evaluation outputs.
- [ ] Clear distinction between original model, pretrained model, adapted model, and agent/tool system.
- [ ] Reviewed source and data/model licenses.
- [ ] Versioned configs, dependency lock, data/model manifests, run logs, and hashes.
- [ ] Actual results table, figures, failure analysis, and limitations.
- [ ] Clean installation and offline demonstration.
- [ ] No fabricated claims.
- [ ] Explicit approval for public release of eligible artifacts.

### Final standard

AURORA should be sufficiently transparent that an independent researcher or developer can inspect the architecture, reproduce a bounded run, challenge the conclusions, and improve the system.

**Build a model. Train it. Measure it. Verify it. Publish only what the evidence supports.**

---

## 27. Research and implementation references

These are references for learning, implementation decisions, licensing review, and reproducible evaluation. Do not copy their code, text, or datasets beyond the terms that apply. Verify current versions and terms before integrating.

### Model architecture and training

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — foundational Transformer paper.
- [Andrej Karpathy: Build nanoGPT](https://github.com/karpathy/build-nanogpt) — educational reference for implementing and training a GPT-style model; AURORA must document its own implementation decisions.
- [PyTorch documentation](https://docs.pytorch.org/) — authoritative framework reference.
- [Hugging Face causal language modeling guide](https://huggingface.co/docs/transformers/en/tasks/language_modeling).
- [Hugging Face Tokenizers: training a BPE tokenizer](https://huggingface.co/docs/tokenizers/python/latest/quicktour.html).
- [Hugging Face PEFT: LoRA guide](https://huggingface.co/docs/peft/main/conceptual_guides/lora).
- [SmolLM3 technical write-up](https://huggingface.co/blog/smollm3) — reference for transparent model-training documentation and the compute requirements of substantially larger small language models.

### Financial reasoning and evaluation

- Chen et al. (2021), [FinQA: A Dataset of Numerical Reasoning over Financial Data](https://aclanthology.org/2021.emnlp-main.300/), EMNLP 2021, DOI: 10.18653/v1/2021.emnlp-main.300.
- [Original FinQA repository](https://github.com/czyssrs/FinQA).
- [IBM Research FinQA dataset card](https://huggingface.co/datasets/ibm-research/finqa).
- [Microsoft FinanceBenchmark](https://github.com/microsoft/FinanceBenchmark) — related work on financial agent evaluation; use as a research reference, not a claimed comparable result.

### Tool use and agent reliability

- [Model Context Protocol](https://modelcontextprotocol.io/) — optional interoperability reference.
- [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) — related work on tool execution, tracing and guardrails.
- [Promptfoo](https://github.com/promptfoo/promptfoo) — related work on model evaluation and automated testing.

### Publication and development

- [Hugging Face model cards](https://huggingface.co/docs/hub/main/model-cards).
- [Hugging Face annotated model card](https://huggingface.co/docs/hub/en/model-card-annotated).
- [GitHub Copilot repository custom instructions](https://docs.github.com/en/copilot/how-tos/copilot-on-github/customize-copilot/add-custom-instructions/add-repository-instructions).
- [GitHub Copilot agent sessions](https://docs.github.com/en/copilot/how-tos/github-copilot-app/agent-sessions).

---

**Project owner:** Felix Kerbel  
**Current status:** M0 repository foundation implemented; the research and model milestones remain prospective.