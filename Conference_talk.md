<div align="center">

# Analytics Engineering for AI: Data Modeling as the Grounding Layer for LLM Agents over Behavioral Event Data

**Vamshi Medisetty**<br/>
*Microsoft, Redmond, WA, USA*

*Preprint, Version 0.3, December 2026. Work in progress: experimental results are preliminary.*

</div>

---

***Abstract*—Large language model (LLM) agents are increasingly deployed as natural-language
interfaces to enterprise data. Their accuracy is usually evaluated on clean relational schemas,
yet much high-value business data arrives as raw behavioral event streams. Such data has no
explicit sessions, has non-linear conversion funnels, carries automated traffic and has sparse
attributes. In these conditions an agent rarely fails visibly; instead it supplies its own
business definitions and returns plausible but incorrect answers. We argue that *analytics
engineering*, the discipline of turning raw data into modeled, governed and tested datasets, is a
necessary grounding layer for AI systems over business data. We make three contributions. First, a
framework that maps analytics-engineering assets to the capabilities they give seven classes of AI
use cases, together with a six-level maturity model. Second, an open, reproducible benchmark that
isolates data representation as the independent variable: a single LLM answers identical questions
over 42,448,764 real e-commerce events represented four ways (raw logs, a sessionized semantic
layer, a lightweight ontology, and an ontology with explicit domain axioms and retrieval of
solved example queries). Third, a characterization of how the raw data misleads: an inverted
funnel in which 53.7% of purchasing sessions contain no add-to-cart event, unreliable vendor
session identifiers, and 31.84% missing category labels. Preliminary results show the raw-log
agent answering one of three descriptive questions correctly, while every modeled representation
answers all of its completed runs correctly. In one case, the raw-log agent supplied its own
definition of bot traffic and overstated revenue by 2.6% (US$4.4M) without raising any error.*

***Index Terms*—analytics engineering, large language models, LLM agents, text-to-SQL, semantic
layer, ontology, clickstream, sessionization, data modeling, evaluation.**

---

## I. Introduction

Natural-language access to data is now a common interface to analytics systems. An LLM agent turns
a question such as *"why did conversion fall in electronics?"* into queries or tool calls, runs them
and reports an answer. Text-to-SQL benchmarks such as Spider [1] and BIRD [2] have tracked rapid
progress on this task. Those benchmarks mostly use relational schemas in which business entities,
keys and meanings are explicit.

A large share of commercially important data does not look like that. Product telemetry, web
clickstreams and application logs record one row per interaction. The concepts analysts reason
with, such as *session*, *funnel stage*, *conversion* and *bot*, are not stored in these tables.
They are **derived** by business rules that live in transformation code, documentation and the
experience of analytics engineers. When an LLM agent queries raw events directly, it has to
reconstruct these definitions. Our central observation is that it does so **without saying so**,
and the result is an answer that looks correct and often isn't.

Traditional analytics relied on a person reading the output to catch implausible numbers. With
agents, the consumer of the data model is a machine. This changes what analytics engineering is
for: it becomes the place where business semantics are made explicit, typed and testable so that
machine consumers receive definitions instead of inventing them.

This paper studies that shift and makes three contributions:

1. **A framework** (Section III) relating analytics-engineering assets (modeled entities, governed
   metrics, explicit states, data contracts, relationship models and evaluation datasets) to seven
   classes of AI use cases, with a six-level maturity model for AI readiness.
2. **An open, reproducible benchmark** (Section IV) that holds the LLM, decoding parameters and
   question text constant and varies only the data representation across four tiers, built on
   42.4 million public e-commerce events with ground truth computed deterministically in SQL.
3. **An empirical characterization** (Section V) of how raw behavioral data misleads LLM agents,
   with preliminary accuracy results and a qualitative analysis of a confident wrong answer.

We pose the following research questions:

- **RQ1:** How does agent accuracy change as event data moves from raw logs to a semantic layer,
  to an ontology, and to an ontology with explicit domain knowledge?
- **RQ2:** What kinds of errors do agents make on raw behavioral data, and which modeling
  constructs prevent them?
- **RQ3:** What are the token and latency costs of each representation?

Section II reviews related work. Section III presents the framework. Section IV describes the case
study methodology and Section V the preliminary results. Section VI discusses implications,
Section VII addresses threats to validity, Section VIII outlines future work, and Section IX concludes.

---

## II. Background and Related Work

### A. Analytics Engineering and Dimensional Modeling

Dimensional modeling [3] established the practice of reorganizing operational data around
business processes, entities and conformed definitions for analytical use. Analytics engineering
extends this tradition with software-engineering practices, such as version-controlled
transformations, automated tests and documentation, applied to warehouse and lakehouse
platforms [4], [5]. Its traditional consumers are people using BI tools. This paper considers its
role when the consumer is an AI system.

### B. Text-to-SQL and LLM Agents

Spider [1] introduced large-scale, cross-domain text-to-SQL evaluation. BIRD [2] moved toward
realistic, large, "dirty" databases and showed that external knowledge and data values substantially
affect accuracy. Both evaluate the generation of SQL for a given schema. This work instead holds the
model constant and varies the **representation** of the same underlying data, including
representations that replace free-form SQL with typed tools.

### C. Retrieval-Augmented Generation

Retrieval-augmented generation (RAG) [6] grounds generation in retrieved context. Tier 4 of our
benchmark applies a lightweight version of this idea to analytics: it retrieves solved example
queries and supplies explicit domain axioms to the agent.

### D. Knowledge Graphs, Ontologies and LLMs

Combining LLMs with structured knowledge graphs is an active research area [7]. Most work assumes a
curated knowledge graph and dedicated graph infrastructure. We study a **lightweight ontology**:
typed, weighted relationships derived from modeled sessions, stored as a lakehouse table and
traversed in memory with NetworkX [8]. This asks whether relationship modeling can be adopted
without operating a graph database.

### E. Lakehouse Platforms

The benchmark runs on a lakehouse architecture [5]. It uses Apache Spark [9] for distributed
transformation and Delta Lake [4] for ACID table storage, which provides reproducible, versioned
inputs for every experimental tier.

---

## III. A Framework for Analytics Engineering for AI

### A. The Changing Consumer of the Data Model

TABLE I contrasts three eras of data consumption. The key change is in the last column: what
happens when a business definition is missing.

**TABLE I. Eras of Data Consumption**

| Era | Primary consumer | Requirement on data | Behavior when a definition is missing |
|---|---|---|---|
| Reporting | Analyst writing SQL | Clean tables | Analyst seeks clarification |
| Self-service BI | Business user | Governed metrics, curated dashboards | Visible inconsistency between dashboards |
| AI and agents | LLM, agent, retrieval or ML pipeline | Machine-readable semantics | **Model supplies a definition and answers confidently** |

We call the last behavior *silent semantic failure*: no error is raised, the output looks
plausible, and the mistake can only be found by comparing against a governed definition.

### B. Mapping Analytics-Engineering Assets to AI Capabilities

**TABLE II. Analytics-Engineering Assets and the Capability Each Gives AI Systems**

| Asset | Capability given to AI consumers |
|---|---|
| Modeled entities (sessions, customers, orders) | Reasoning at the correct grain rather than over raw events |
| Governed metrics (semantic layer) | A single definition of each KPI, consistent across phrasings |
| Explicit derived states (funnel stage, lifecycle, bot flag) | Business concepts as queryable columns instead of inferred logic |
| Data tests and contracts | Guarantees the consumer can rely on (non-null, unique, accepted values) |
| Documentation and metadata | Context that can be retrieved and included in prompts |
| Relationship models (lightweight ontology) | Multi-hop reasoning reduced to a lookup |
| Curated samples and golden datasets | Deterministic ground truth for evaluation |

### C. AI Use Cases that Depend on Analytics Engineering

TABLE III lists seven classes of AI use cases, the failure each shows without analytics
engineering, and the asset that addresses it.

**TABLE III. AI Use Cases, Failure Modes, and Mitigating Assets**

| # | Use case | Failure without analytics engineering | Mitigating asset |
|:--:|---|---|---|
| U1 | Conversational analytics / data agents | Agent supplies its own definitions of sessions, funnels and filters | Semantic layer; typed tools; explicit states |
| U2 | RAG over structured business data | Retrieval returns raw fragments without definitions | Entity-level, documented, retrieval-ready tables |
| U3 | LLM enrichment inside pipelines (e.g., intent tagging) | Unvalidated free-text output; schema drift | Typed output contracts; consistency checks; quarantine |
| U4 | Features for ML and AI models | Train/serve skew; inconsistent session logic | Shared definitions between the semantic layer and features |
| U5 | Evaluation datasets and golden answers | Hand-written, stale answer keys; LLM-as-judge non-determinism | SQL-computed ground truth from governed models |
| U6 | AI observability and cost analytics | Infrastructure failures counted as reasoning failures | Modeled interaction facts with explicit status |
| U7 | AI governance and auditability | Answers cannot be traced to a definition | Lineage; versioned definitions; recorded queries |

These patterns generalize beyond e-commerce. Product telemetry (activation and retention),
streaming media (engagement and completion), financial onboarding funnels and gameplay telemetry
all depend on derived concepts that are absent from the raw records.

### D. A Maturity Model for AI-Ready Data

**TABLE IV. AI-Readiness Maturity Model**

| Level | Name | Characteristics | AI capability supported |
|:--:|---|---|---|
| 0 | Raw | Raw event tables only | Minimal; definitions supplied ad hoc |
| 1 | Cleaned | Typed, deduplicated, nulls handled | Simple lookups and counts |
| 2 | Modeled | Entities, sessions, explicit states | Descriptive questions at the right grain |
| 3 | Governed | Semantic layer, metric definitions, tests | Consistent KPI answers |
| 4 | Connected | Typed relationships (ontology) | Multi-hop diagnostic questions |
| 5 | AI-native | Contracts, domain axioms, golden datasets, AI telemetry | Trustworthy, auditable, measurable AI |

The four benchmark tiers in Section IV correspond roughly to Levels 0–1, 2–3, 4 and 5.

### E. Design Principles

From the framework we derive eight principles, which the case study puts into practice:

- **P1, Definitions before prompts:** business rules that can be encoded in the model should not be encoded in the prompt.
- **P2, Model the grain of reasoning:** expose sessions and customers, not raw events.
- **P3, Make states explicit:** represent funnel stage, bot status and similar concepts as columns.
- **P4, Never drop rows silently:** impute explicit `unknown` and `uncategorized` values.
- **P5, Relationships are data:** pre-compute multi-hop relationships as typed, weighted edges.
- **P6, Typed in, typed out:** validate every LLM input and output against a schema.
- **P7, Prefer tools to free-form SQL:** constrain the agent's action space using governed models.
- **P8, Evaluate deterministically:** compute ground truth in SQL; separate infrastructure failures from reasoning failures.

---

## IV. Case Study Methodology

### A. Dataset

We use the publicly available REES46 multi-category e-commerce behavioral dataset for October
2019 [10]. It contains 42,448,764 events with schema (`event_time`, `event_type`, `product_id`,
`category_id`, `category_code`, `brand`, `price`, `user_id`, `user_session`). Event types are
`view`, `cart` and `purchase`. TABLE V summarizes the volume.

**TABLE V. Dataset Volume by Event Type**

| Event type | Events | Distinct users | Distinct vendor sessions |
|---|---:|---:|---:|
| view | 40,779,399 | 3,022,130 | 9,242,653 |
| cart | 926,516 | 337,117 | 573,097 |
| purchase | 742,849 | 347,118 | 629,560 |
| **Total** | **42,448,764** | | |

### B. Data Layers

The data is processed into layers using PySpark on Delta Lake (Fig. 1).

```mermaid
flowchart LR
    A[("REES46<br/>42.45M events")] --> B["Bronze<br/>bronze_events"]
    B --> C["Silver<br/>silver_sessions (9.44M)"]
    C --> D["Ontology<br/>ont_edges"]
    C --> S["Sample<br/>gold_sampled_sessions (3,000)"]
    B --> T1["Tier 1"]
    C --> T2["Tier 2"]
    D --> T3["Tier 3"]
    D --> T4["Tier 4"]
```
*Fig. 1. Data layers and the agent tier that reads from each.*

*1) Bronze:* raw CSV is ingested with an explicit schema, timestamps are parsed, and the result is
stored as a Delta table without further transformation.

*2) Silver (semantic layer):* events are partitioned by (`user_id`, `user_session`) and ordered by
time. A new session episode begins when the gap $\Delta t$ to the preceding event satisfies

$$\Delta t > 1800\ \text{s},$$

that is, 30 minutes of inactivity. The session identifier is the vendor session identifier
concatenated with the episode index. Missing `category_code` and `brand` values are imputed as
`uncategorized` and `unknown`. Within each session, we compute brand switches and price
step-downs (consecutive same-category events where the brand changed or the price decreased), and
a compact `action_sequence` of the first 15 events for LLM context. A session is flagged as a
suspected bot when

$$n > 100 \ \lor\ \left(n > 10 \ \land\ \frac{d}{n} < 0.5\ \text{s}\right),$$

where $n$ is the number of events and $d$ the session duration. Each session is assigned exactly
one funnel outcome by ordered rules: `direct_purchase_no_cart` (purchase, no cart),
`standard_purchase`, `cart_abandoned`, `single_event_bounce` (exactly one view), and
`multi_view_browse`. This compresses 42,448,764 events into 9,437,480 sessions, a ratio of about 4.5:1.

*3) Lightweight ontology:* non-bot sessions are aggregated into typed, weighted, directed edges
between brand and category nodes: `SWITCHED_BRAND_TO` (brand → brand), `ABANDONED_BRAND_CART`,
`BYPASSED_CART_DIRECT_BUY` and `PURCHASED_BRAND` (category → brand). Each edge carries a session-count
weight, a revenue impact and a context category. Edges are validated against a Pydantic contract,
stored as a Delta table and loaded into an in-memory NetworkX multigraph [8].

*4) Stratified sample:* 3,000 non-bot sessions, 600 per funnel outcome, drawn with a fixed random
seed, serve as input for structured intent tagging (use case U3).

### C. Agent Tiers

All tiers use the same LLM at temperature 0, receive the same question text, and return the same
typed response schema. TABLE VI describes them.

**TABLE VI. Experimental Tiers**

| Tier | Representation | Action space | Maturity level |
|---|---|---|:--:|
| T1 | Raw events (`bronze_events`) | Free-form Spark SQL | 0–1 |
| T2 | Sessionized semantic layer (`silver_sessions`) | Free-form Spark SQL | 2–3 |
| T3 | Lightweight ontology | Typed graph tools, no domain prompting | 4 |
| T4 | Ontology + domain axioms + retrieval of example queries | Typed graph tools with grounding | 5 |

In T1 and T2, a first LLM call generates SQL, the SQL is executed, and a second call extracts a
structured answer from the result. T4 adds explicit domain axioms (for example, that cart events
are optional before purchase) and TF-IDF retrieval of similar solved queries. Every response
records the numeric or entity answer, the generated SQL or tool call, prompt and completion tokens,
latency and any execution error.

### D. Question Suite

Version 0.1 contains ten questions in two classes (TABLE VII).

**TABLE VII. Benchmark Questions (v0.1)**

| ID | Class | Question |
|---|---|---|
| BI_01–03 | Descriptive | Known-brand purchase revenue in electronics, appliances and computers, excluding bot traffic |
| BI_04–05 | Descriptive | Share of known-brand purchasing sessions that bypassed the cart (electronics, appliances) |
| CAUSAL_01–03 | Multi-hop | Most frequent competitor brand shoppers switch to after abandoning Samsung, Apple and Xiaomi |
| CAUSAL_04–05 | Multi-hop | Brand with the most abandoned carts (electronics, appliances) |

### E. Ground Truth and Scoring

Ground truth is computed at run time with deterministic SQL over the Silver and ontology tables, so
the answer key is reproducible and changes only if the governed definitions change. A descriptive
answer $\hat{y}$ is scored correct when

$$\frac{|\hat{y} - y|}{y} \le 0.02,$$

where $y$ is the ground truth. A multi-hop answer is correct when the expected entity appears in the
returned entity (case-insensitive). No LLM is used as a judge.

### F. Controls and Run Hygiene

The model, temperature, question wording and ground truth are held constant across tiers. Calls
that fail because of provider rate limits are an infrastructure failure, not a reasoning failure.
They are excluded from accuracy, token and latency statistics and reported separately as *not run*.

---

## V. Preliminary Results

### A. Characterization of the Raw Data (RQ2)

*1) Funnel inversion:* more distinct users purchase than add to cart. A naive user-level
cart-to-purchase rate is

$$\frac{347{,}118}{337{,}117} \approx 103.0\%,$$

and the vendor-session-level equivalent is $629{,}560 / 573{,}097 \approx 109.9\%$. After
sessionization, 338,482 of 630,451 non-bot purchasing sessions (**53.7%**) contain no cart event. An
agent that assumes a linear *view → cart → purchase* funnel therefore produces impossible conversion rates.

*2) Unreliable session identifiers:* of 9,244,421 vendor session identifiers, 348 are shared by more
than one user, 17,086 span more than 24 hours, and 112 contain more than 200 events.

*3) Attribute sparsity:* `category_code` is null in 31.84% of events and `brand` in 14.40%. All other
columns are complete. Unguarded aggregation by category therefore silently omits about a third of events.

*4) Session distribution:* TABLE VIII gives the resulting non-bot session outcomes.

**TABLE VIII. Non-Bot Session Outcomes in the Semantic Layer**

| Outcome | Sessions | Mean events | Mean duration (s) | Mean brand switches | Revenue (US$) |
|---|---:|---:|---:|---:|---:|
| multi_view_browse | 5,100,659 | 6.3 | 344.1 | 1.26 | — |
| single_event_bounce | 3,420,738 | 1.0 | 0.0 | 0.00 | — |
| direct_purchase_no_cart | 338,482 | 6.7 | 438.6 | 0.83 | 101.9M |
| standard_purchase | 291,969 | 8.1 | 427.8 | 0.66 | 127.9M |
| cart_abandoned | 283,500 | 7.9 | 421.7 | 1.03 | — |

Suspected bots make up 2,132 sessions (0.023%) but average about 130 events, about 5,500 s and about
30 brand switches per session. They are rare, but extreme enough to distort per-session averages if left in.

### B. Accuracy (RQ1)

An initial sweep of the ten questions across four tiers (40 runs) was largely disrupted by
provider rate limiting. Only BI_01–BI_03 completed. TABLE IX reports accuracy on completed runs.

**TABLE IX. Preliminary Accuracy on Completed Runs (BI_01–BI_03)**

| Tier | Correct / valid runs |
|---|:--:|
| T1 Raw logs | 1 / 3 |
| T2 Semantic layer | 3 / 3 |
| T3 Ontology | 2 / 2 (1 not run) |
| T4 Ontology + domain knowledge | 3 / 3 |

We stress that $n = 3$ questions does not support statistical conclusions. These results show
the direction of the effect and do not measure its size.

### C. Qualitative Analysis: A Silent Semantic Failure

For BI_01 (*"total purchase revenue for known brands in electronics, excluding bot traffic"*), the
ground truth is US\$171.41M. The T1 agent, which has no bot definition available, wrote its own:
it excluded vendor sessions with more than 100 events using a correlated subquery. It returned
US\$175.81M, a relative error of +2.56% (US\$4.4M), outside tolerance. No execution error was
raised and the SQL is syntactically and semantically plausible. The T2 agent filtered on the governed
`is_bot_suspect` attribute and returned US\$172.84M (+0.83%, within tolerance). T3 and T4 called a typed
tool, `get_category_revenue_and_funnel('electronics')`, and returned the ground-truth value exactly.

This case illustrates silent semantic failure (Section III-A). The error comes not from a
SQL mistake but from a **substituted business definition**. Principles P1 and P3 remove the
need for the agent to substitute anything.

### D. Cost and Latency (RQ3)

Token and latency measurements from the initial sweep include time spent in rate-limit
backoff and are not reported. They will be reported once the complete re-run finishes.

---

## VI. Discussion

**Analytics engineering as AI grounding.** Our findings support treating the semantic layer as a
grounding mechanism for AI rather than a convenience for people. Each definition missing from
the data model is a definition the agent will supply, and it will not report doing so.

**Different layers address different errors.** The semantic layer addresses *definitional* errors
(sessions, bots, funnel states). The ontology is designed for *structural* errors in multi-hop
reasoning, and explicit domain axioms for cases where the data violates textbook assumptions,
such as the inverted funnel. Confirming this division across both question classes is the
main goal of the full evaluation.

**Ontologies without graph infrastructure.** The ontology tier is a lakehouse table plus an in-memory
graph library, which suggests that relationship modeling can be adopted incrementally within existing
analytics-engineering workflows.

**The analytics engineer's expanding role.** The framework implies an extended remit: modeling for
machine consumers, exposing metrics to agents, writing contracts for LLM inputs and outputs,
building lightweight ontologies, and owning AI evaluation and observability data.

---

## VII. Threats to Validity

*Internal validity.* Ground truth is computed from the governed Silver definitions, which could
favor tiers that use those definitions. We consider this realistic, since an organization's metrics
are defined by its governed models, but we note it explicitly and plan to add questions whose ground
truth is computed from raw events alone. Early rate limiting contaminated the first sweep. Affected
runs are excluded rather than scored.

*External validity.* Results come from one dataset (one retailer, one month) and one model family.
Generalization to other domains, time periods and models still has to be shown.

*Construct validity.* Entity scoring uses case-insensitive substring matching, which may be lenient.
The ±2% numeric tolerance is a design choice, and sensitivity to it will be reported.

*Statistical conclusion validity.* With three completed questions and one run per question, no
inferential claims are made.

---

## VIII. Future Work

Planned work includes: (i) completing the ten-question evaluation with rate-limit-safe, resumable
execution; (ii) expanding to 50 questions (25 descriptive, 25 multi-hop) with repeated runs per
question and confidence intervals; (iii) structured LLM intent tagging of the stratified sample,
with schema-violation and consistency-rejection rates reported (use case U3); (iv) replication with
a second LLM family and a second month (November 2019); and (v) reporting token and latency costs per tier (RQ3).

---

## IX. Conclusion

LLM agents over raw behavioral data rarely fail loudly; they fail by quietly supplying business
definitions. We argued that analytics engineering, through modeled entities, governed metrics,
explicit states, contracts, relationship models and evaluation datasets, is the discipline that
makes those definitions explicit for machine consumers. We introduced a framework, a maturity model
and design principles for analytics engineering for AI, and an open benchmark over 42.4 million real
events that isolates data representation as the experimental variable. Preliminary evidence is
consistent with our thesis: the raw-log agent substituted its own definition and erred by
US\$4.4M without raising an error, while modeled representations answered correctly. In short, the
LLM can write the query, but the data model has to supply what the terms mean.

---

## Acknowledgment

The author thanks REES46 for making the behavioral dataset publicly available.

## Data and Code Availability

All notebooks, schemas and agent code are available at
https://github.com/vamshimedisetty/event-logs-llm-benchmarks. Notebook cell outputs are committed so
that every reported figure can be traced to an execution. The raw dataset is not redistributed and
can be obtained from [10].

---

## References

[1] T. Yu *et al.*, "Spider: A large-scale human-labeled dataset for complex and cross-domain semantic parsing and text-to-SQL task," in *Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)*, 2018.

[2] J. Li *et al.*, "Can LLM already serve as a database interface? A BIg bench for large-scale database grounded text-to-SQLs," in *Advances in Neural Information Processing Systems (NeurIPS)*, Datasets and Benchmarks Track, 2023.

[3] R. Kimball and M. Ross, *The Data Warehouse Toolkit: The Definitive Guide to Dimensional Modeling*, 3rd ed. Indianapolis, IN, USA: Wiley, 2013.

[4] M. Armbrust *et al.*, "Delta Lake: High-performance ACID table storage over cloud object stores," *Proc. VLDB Endowment*, vol. 13, no. 12, 2020.

[5] M. Armbrust, A. Ghodsi, R. Xin, and M. Zaharia, "Lakehouse: A new generation of open platforms that unify data warehousing and advanced analytics," in *Proc. Conf. Innovative Data Systems Research (CIDR)*, 2021.

[6] P. Lewis *et al.*, "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.

[7] S. Pan *et al.*, "Unifying large language models and knowledge graphs: A roadmap," *IEEE Trans. Knowledge and Data Engineering*, 2024.

[8] A. A. Hagberg, D. A. Schult, and P. J. Swart, "Exploring network structure, dynamics, and function using NetworkX," in *Proc. 7th Python in Science Conf. (SciPy)*, 2008.

[9] M. Zaharia *et al.*, "Apache Spark: A unified engine for big data processing," *Commun. ACM*, vol. 59, no. 11, 2016.

[10] REES46 Marketing Platform, "eCommerce behavior data from multi category store," Kaggle dataset, 2019/2020. [Online]. Available: https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store
