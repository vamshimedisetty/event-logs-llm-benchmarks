<div align="center">

# Semantic Data Modeling for the Age of AI

### A case-study benchmark in analytics engineering

*When an AI agent answers a business question, how much of the right answer comes from the model,
and how much comes from the data model underneath it?*

<br/>

![open source](https://img.shields.io/badge/100%25-open--source%20stack-2ea44f)
![vendor neutral](https://img.shields.io/badge/vendor-neutral-2ea44f)
![python](https://img.shields.io/badge/Python-PySpark%20·%20Delta%20Lake%20·%20Pydantic%20·%20NetworkX-3776AB)
<br/>
![events](https://img.shields.io/badge/case%20study%20%231-42.4M%20clickstream%20events-4C78A8)
![sessions](https://img.shields.io/badge/modeled-9.4M%20sessions-54A24B)
![tiers](https://img.shields.io/badge/data%20layers%20compared-4-F58518)
![status](https://img.shields.io/badge/benchmark-in%20progress-E45756)

</div>

---

> ### 🔓 Open source, vendor neutral
>
> Every component of this benchmark is an **open-source Python package**: Apache Spark (PySpark),
> Delta Lake, Pydantic, NetworkX, pandas, and the open-source `openai` client pointed at any
> OpenAI-compatible endpoint. The Tier 4 retriever is plain Python with no extra dependencies.
>
> **No proprietary features are used.** There's no vendor AI assistant, no proprietary semantic-layer
> or metrics product, and no managed vector search. The notebooks happen to run on Databricks as a
> convenient Spark host, and the only platform-specific parts are conveniences: a notebook widget for
> the API key, a storage-volume path, and three-part table names. Swap those and the code runs on any
> Spark 3.5 + Delta Lake setup. **This is a study of data modeling, not a product pitch.**

---

## 📌 Contents

| | Section | |
|:--:|---|---|
| 1 | [The question](#1--the-question) | Why this study exists |
| 2 | [The idea in one picture](#2--the-idea-in-one-picture) | Four layers, one agent |
| 3 | [Case study #1: e-commerce clickstream](#3--case-study-1-e-commerce-clickstream) | What's really in 42M raw events |
| 4 | [The four layers, explained](#4--the-four-layers-explained) | Raw → semantic → ontology → ontology + knowledge |
| 5 | [Why an ontology?](#5--why-an-ontology) | The case for modeling relationships |
| 6 | [Tier 3 vs Tier 4](#6--tier-3-vs-tier-4-structure-vs-structure--knowledge) | Structure alone vs structure + knowledge |
| 7 | [How we measure](#7--how-we-measure) | A standard question set and a difficulty ladder |
| 8 | [What we measure](#8--what-we-measure) | Eight metrics, including the one that matters most |
| 9 | [Early results](#9--early-results) | Preliminary signal and an example failure |
| 10 | [Run it yourself](#10--run-it-yourself) | Reproduce every number |
| 11 | [Roadmap](#11--roadmap) | What's next |

---

## 1. 🎯 The question

Companies are connecting AI agents to their data. You ask *"what was electronics revenue
last month, excluding bots?"* and an agent writes the SQL, runs it, and answers in a confident paragraph.

On a clean demo table, that works well. On **real operational data** it often doesn't, and
**it rarely fails in a visible way**. Real data is missing the things analysts take for granted:

```text
   What the analyst means            What the raw table actually has
   ─────────────────────────         ───────────────────────────────────────
   "a session"                  →    a vendor ID that sometimes spans days or users
   "conversion"                 →    three event types and no funnel
   "excluding bots"             →    nothing. Bots aren't labeled anywhere
   "by category"                →    a column that's empty 32% of the time
```

When those definitions are missing, a person stops and asks a colleague. **An AI agent fills
in its own definition** and returns a plausible number that's wrong, with no error.

So this project asks a practical question that every data team is about to face:

> ## *If the AI can write the SQL, is data modeling still worth it?*
> ## *And if so, which kind of modeling, and how much?*

We answer it the way an engineer would: **hold the AI constant, change only the data model, and measure.**

---

## 2. 🧭 The idea in one picture

```mermaid
flowchart LR
    Q(["❓ Same question<br/>same model<br/>temperature 0"])

    subgraph L["The only thing that changes: the data layer"]
        direction TB
        T1["🥉 <b>Tier 1 · Raw logs</b><br/>42.4M events<br/>agent writes SQL"]
        T2["🥈 <b>Tier 2 · Semantic layer</b><br/>9.4M modeled sessions<br/>agent writes SQL"]
        T3["🕸️ <b>Tier 3 · Ontology</b><br/>typed relationships<br/>agent calls typed tools"]
        T4["🧠 <b>Tier 4 · Ontology + knowledge</b><br/>+ domain axioms<br/>+ retrieved examples"]
    end

    G[("✅ Ground truth<br/>computed by SQL")]

    Q --> T1 & T2 & T3 & T4
    T1 & T2 & T3 & T4 --> S{"⚖️ Score"}
    G --> S
    S --> R["📊 accuracy · silent errors<br/>tokens · latency · cost"]
```

Each tier moves **more business meaning out of the prompt and into the data**:

```text
                 where do the business definitions live?

  Tier 1  ██████████████████████████████  in the agent's head (it guesses them)
  Tier 2  ████████████░░░░░░░░░░░░░░░░░░  in modeled columns (sessions, bot flag, funnel state)
  Tier 3  ██████░░░░░░░░░░░░░░░░░░░░░░░░  in typed relationships the agent can traverse
  Tier 4  ███░░░░░░░░░░░░░░░░░░░░░░░░░░░  in relationships + explicit rules + worked examples

          ████ = how much the agent has to work out on its own
```

---

## 3. 🛒 Case study #1: e-commerce clickstream

> Clickstream is the **first** case study, not the whole story. It was chosen because it has every
> property that makes AI over operational data hard: no explicit state, non-linear behavior, bot noise,
> and sparse attributes. The same method applies to product telemetry, app events, IoT streams and
> support logs.

**Dataset:** [REES46 multi-category e-commerce behavior data](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store),
October 2019. It's public, real, and large: **42,448,764 events** from more than 3 million shoppers.

### 🔍 What's hiding in the raw data

<table>
<tr>
<td width="33%" valign="top">

#### 🔄 The funnel runs backwards

```text
 view      ████████████ 3,022,130
 cart      █            337,117
 purchase  █            347,118 ⬅
```
**More shoppers buy than add to cart.**

After sessionization: **53.7%** of purchasing sessions **never touched a cart.**

An agent that assumes `view → cart → purchase` computes cart-to-purchase conversion as **103%**.

</td>
<td width="33%" valign="top">

#### 🪪 Session IDs are unreliable

Of **9,244,421** vendor session IDs:

| | |
|---|---:|
| 👥 shared by **2+ users** | 348 |
| ⏳ last **more than 24 h** | 17,086 |
| 🤖 **200+ events** | 112 |

`GROUP BY user_session` is quietly wrong for all of these.

</td>
<td width="33%" valign="top">

#### 🕳️ The catalog has holes

```text
 category_code  ██████░░░░░░░ 31.84% null
 brand          ███░░░░░░░░░░ 14.40% null
 everything else             0.00% null
```

`GROUP BY category_code` drops **almost a third of the data** without any warning.

</td>
</tr>
</table>

> 💡 **None of these problems raise an error.** Each one shifts the answer quietly, and quiet
> errors are the main risk when AI is the one reading the data.

---

## 4. 🏗️ The four layers, explained

```mermaid
flowchart LR
    RAW[("🗃️ CSV<br/>42.45M rows")] --> B["🥉 <b>bronze_events</b><br/>one row per click"]
    B --> S["🥈 <b>silver_sessions</b><br/>one row per real session"]
    S --> O["🕸️ <b>ont_edges</b><br/>brand ↔ category<br/>relationships"]
    S --> SM["🎯 <b>gold_sampled_sessions</b><br/>3,000 stratified"]
    O --> G["📈 <b>NetworkX graph</b><br/>in memory"]

    style B fill:#CD7F32,color:#fff,stroke:#8a5a22
    style S fill:#A8A9AD,color:#000,stroke:#6d6e70
    style O fill:#2B5C8F,color:#fff,stroke:#1b3a5c
    style G fill:#2B5C8F,color:#fff,stroke:#1b3a5c
    style SM fill:#54A24B,color:#fff,stroke:#356b2f
```

### 🥉 Tier 1: raw logs (*"figure it out yourself"*)

The agent gets the event table schema and a question, nothing else. It has to work out sessions, funnels and
bot filtering in SQL every time it answers.

> **Tests:** *Can a capable LLM rebuild business logic from raw data on its own?*

### 🥈 Tier 2: semantic layer (*"here's what things mean"*)

42.45M clicks are rebuilt into **9,437,480 sessions** using PySpark window functions:

| 🧩 Modeling decision | How it's implemented | Problem it removes |
|---|---|---|
| **Never merge two people** | Window over `(user_id, user_session)` | Shared session IDs |
| **Split stale sessions** | New session after **30 min** of inactivity | 24-hour "sessions" |
| **Flag bots once, centrally** | `> 100 events` **or** `> 10 events averaging < 0.5 s apart` | Each prompt inventing its own bot rule |
| **Make the funnel explicit** | `funnel_outcome` assigned by ordered rules | The linear-funnel assumption |
| **Never drop a row silently** | `NULL` → `uncategorized` / `unknown` | Missing data in `GROUP BY` |
| **Capture behavior, not just totals** | `brand_switch_count`, `price_step_down_count` | Hard-to-write window logic |
| **Make sessions LLM-readable** | `action_sequence`: first 15 events as compact tokens | Context-window bloat |

```mermaid
pie showData title Non-bot sessions by funnel outcome
    "multi_view_browse" : 5100659
    "single_event_bounce" : 3420738
    "direct_purchase_no_cart" : 338482
    "standard_purchase" : 291969
    "cart_abandoned" : 283500
```

| Outcome | Sessions | Avg events | Avg brand switches | Revenue |
|---|---:|---:|---:|---:|
| 🧭 `multi_view_browse` | 5,100,659 | 6.3 | 1.26 | — |
| 👋 `single_event_bounce` | 3,420,738 | 1.0 | 0.00 | — |
| ⚡ `direct_purchase_no_cart` | 338,482 | 6.7 | 0.83 | **$101.9M** |
| 🛍️ `standard_purchase` | 291,969 | 8.1 | 0.66 | **$127.9M** |
| 🛒 `cart_abandoned` | 283,500 | 7.9 | 1.03 | — |

> 🤖 Only **2,132 sessions (0.02%)** are bots, yet each averages about **130 events** and **30 brand
> switches**. They're rare enough to overlook but heavy enough to skew averages. That's why the bot
> rule belongs in the model, not in each prompt.

The Tier 2 agent gets the session schema plus three usage rules (exclude bots, what counts as a
purchasing session, percentage format), and still writes its own SQL.

> **Tests:** *How much does a clean, well-defined data model fix on its own?*

### 🕸️ Tier 3: ontology (*"here's how things connect"*)

Sessions are rolled up into a **graph of typed, weighted relationships** between brands and categories.
The agent no longer writes SQL. It picks one of a small set of **typed tools** that traverse the graph.

### 🧠 Tier 4: ontology + domain knowledge (*"here's how the business works"*)

The same graph and tools, plus **explicit domain axioms** and **retrieved worked examples**.
Sections 5 and 6 explain why these two tiers exist and how they differ.

---

## 5. 🕸️ Why an ontology?

A semantic layer answers ***"what is this?"*** A session, a bot, a purchase.
An ontology answers ***"how are these things related?"*** Who switched to whom, where carts get
abandoned, which purchases skipped a step.

That difference matters because **the hardest business questions are about relationships:**

> *"When shoppers walk away from Samsung, **which brand do they end up with?**"*

| On a semantic layer (Tier 2) | On an ontology (Tiers 3–4) |
|---|---|
| Find sessions that started on Samsung → find where they ended → exclude same-brand → restrict to the same category → group → rank | `trace_brand_leakage(brand="samsung")` |
| **Five reasoning steps**, each an opportunity to make a mistake | **One typed lookup** over a pre-computed edge |

```mermaid
flowchart LR
    CAT(["📂 category:<br/>electronics"])
    SAM(["🏷️ brand:<br/>samsung"])
    APL(["🏷️ brand:<br/>apple"])
    XI(["🏷️ brand:<br/>xiaomi"])

    SAM -- "SWITCHED_BRAND_TO<br/>(weight = sessions)" --> APL
    SAM -- "SWITCHED_BRAND_TO" --> XI
    CAT -- "ABANDONED_BRAND_CART" --> SAM
    CAT -- "BYPASSED_CART_DIRECT_BUY" --> APL
    CAT -- "PURCHASED_BRAND" --> XI

    style CAT fill:#F58518,color:#fff
    style SAM fill:#2B5C8F,color:#fff
    style APL fill:#2B5C8F,color:#fff
    style XI fill:#2B5C8F,color:#fff
```
<sub>*Illustrative structure. Every real edge carries a session-count `weight`, a `revenue_impact` and a `context_category`.*</sub>

**The four relationship types**

| Edge | From → to | Meaning |
|---|---|---|
| 🔀 `SWITCHED_BRAND_TO` | brand → brand | A session started on one known brand and ended on another |
| 🛒 `ABANDONED_BRAND_CART` | category → brand | Carts abandoned for this brand in this category |
| ⚡ `BYPASSED_CART_DIRECT_BUY` | category → brand | One-click purchases that skipped the cart |
| 🛍️ `PURCHASED_BRAND` | category → brand | Standard purchases that went through the cart |

**The three typed tools the agent can call**

| Tool | What it answers |
|---|---|
| `trace_brand_leakage(brand, category?)` | Where do shoppers go when they leave a brand? |
| `analyze_category_friction(category)` | Which brands lose the most carts in a category? |
| `get_category_revenue_and_funnel(category)` | Revenue, direct-buy share and standard purchases for a category |

### Why it's worth it

| | |
|---|---|
| 🎯 **Smaller action space** | Choosing among 3 typed tools is far more constrained than writing arbitrary SQL over 9.4M rows |
| 🔒 **Definitions can't drift** | The tool computes "direct-buy share" the same way every time |
| 🧾 **Auditable** | Every answer records a tool call such as `get_category_revenue_and_funnel('electronics')` |
| 🪶 **Lightweight** | A Delta table of edges plus an in-memory NetworkX graph. **No graph database to run.** |
| ✅ **Typed** | Edges are checked against a Pydantic `OntologyEdge` contract |

> 💡 **The bet:** for multi-hop "why" questions, modeling **relationships** pays off beyond
> modeling **rows**. Tiers 2 and 3 are compared head to head to test exactly that.

---

## 6. ⚖️ Tier 3 vs Tier 4: structure vs structure + knowledge

Tiers 3 and 4 use **the same graph and the same three tools**. The only difference is what the agent
is **told**. That isolates one question:

> **Is good structure enough, or does an agent also need business knowledge written down?**

```mermaid
sequenceDiagram
    autonumber
    participant U as ❓ Question
    participant T3 as 🕸️ Tier 3
    participant T4 as 🧠 Tier 4
    participant R as 📚 Retriever (TF-IDF)
    participant G as 🕸️ Graph tools

    U->>T3: question only
    T3->>G: picks a tool on its own
    G-->>T3: result
    T3-->>U: answer (generic extraction)

    U->>T4: question
    T4->>R: find similar solved examples
    R-->>T4: top-2 worked examples
    Note over T4: + 4 domain axioms<br/>in system prompt
    T4->>G: picks a tool, guided by axioms + examples
    G-->>T4: result
    T4-->>U: answer (strict extraction rules)
```

| | 🕸️ Tier 3 · Ontology | 🧠 Tier 4 · Ontology + knowledge |
|---|---|---|
| **Graph & tools** | Same 3 typed tools | Same 3 typed tools |
| **System prompt** | *None.* The question goes straight in | A domain-expert role + **4 explicit axioms** |
| **Examples** | None | **Top-2 worked examples**, retrieved per question with TF-IDF |
| **Answer extraction** | Generic: "extract the answer as JSON" | Strict: which metric field to return and the exact entity format |
| **What it tests** | Can the agent route correctly from structure alone? | How much does written-down domain knowledge add? |

**The four domain axioms Tier 4 receives**

```text
 1. Bot traffic is already excluded from every node and edge.
 2. Funnel axiom: one-click checkouts skip the cart (BYPASSED_CART_DIRECT_BUY).
    Total conversions = direct-buy sessions + standard-purchase sessions.
 3. Competitive leakage is modeled as directed SWITCHED_BRAND_TO edges.
 4. Always call the most specific tool first. Never guess numbers.
```

**How retrieval limits answer leakage:** the worked examples use **different brands** (Sony, Huawei) from the
evaluation questions (Samsung, Apple, Xiaomi), so Tier 4 learns *how to route a question*, not *what the
answer is*. One known overlap: two examples mention the **computers** category, which BI_03 also asks
about (though for a different metric). That example will be swapped for a held-out category before the full run. The retriever is a zero-dependency
TF-IDF cosine ranker in pure Python, with no vector database or embedding API.

> 💡 **Why this matters beyond the benchmark:** Tier 4 is what teams actually ship: structure *plus*
> context engineering. Measuring Tier 3 and Tier 4 separately shows how much of the gain comes from
> **modeling** and how much from **prompting**. That tells a team where to invest first.

---

## 7. 📏 How we measure

### One standard question set, run against every tier

Every tier answers **exactly the same questions, worded exactly the same way**, with the same model at
temperature 0. Ground truth is **computed by SQL at run time** from the governed definitions, never typed
in by hand, so the answer key can't go stale.

### The difficulty ladder

Questions are grouped into **five levels**, each harder than the last. Each level adds one more thing
the agent has to understand correctly:

```text
                                                                  ┌──────────────────────┐
                                                                  │ L5 · DIAGNOSTIC      │
                                                                  │ "Why did it change?" │
                                                    ┌─────────────┴──────────────────────┤
                                                    │ L4 · MULTI-HOP RELATIONAL          │
                                                    │ "Where do Samsung shoppers go?"    │
                                      ┌─────────────┴────────────────────────────────────┤
                                      │ L3 · BEHAVIORAL STATE                            │
                                      │ "What share of purchases skipped the cart?"      │
                        ┌─────────────┴──────────────────────────────────────────────────┤
                        │ L2 · GOVERNED METRIC                                           │
                        │ "Revenue for known brands, excluding bots"                     │
          ┌─────────────┴────────────────────────────────────────────────────────────────┤
          │ L1 · DIRECT RETRIEVAL                                                        │
          │ "How many purchase events in October?"                                       │
          └──────────────────────────────────────────────────────────────────────────────┘
            needs:  a column  →  + a business definition  →  + session state
                    →  + relationships  →  + reasoning across several facts
```

| Level | Name | What the agent must get right | Example | Status |
|:--:|---|---|---|:--:|
| **L1** | Direct retrieval | Read a column correctly | *How many purchase events were there in October?* | 📝 planned |
| **L2** | Governed metric | Apply a business definition (bots, known brands) | *Known-brand revenue in electronics, excluding bots* | ✅ 3 questions |
| **L3** | Behavioral state | Reason about session and funnel state | *What share of purchases in appliances skipped the cart?* | ✅ 2 questions |
| **L4** | Multi-hop relational | Traverse relationships between entities | *When shoppers leave Apple, which brand do they switch to?* | ✅ 5 questions |
| **L5** | Diagnostic | Combine several facts into an explanation | *Why is electronics conversion lower than appliances?* | 📝 planned |

**Target: 50 questions, 10 per level.** The current suite (v0.1) has 10 questions covering L2–L4.

### What we expect to see (hypothesis, not a result)

```text
                  L1        L2        L3        L4        L5
                retrieval  metric    state     multi-hop diagnostic
  Tier 1 Raw      ●●●●○     ●●○○○     ●○○○○     ○○○○○     ○○○○○
  Tier 2 Semantic ●●●●●     ●●●●●     ●●●●○     ●●○○○     ●○○○○
  Tier 3 Ontology ●●●○○     ●●●●○     ●●●●○     ●●●●○     ●●○○○
  Tier 4 Onto+KB  ●●●○○     ●●●●●     ●●●●●     ●●●●●     ●●●○○

  ● = expected accuracy   (this is the hypothesis the benchmark is built to test)
```

> ⚠️ This grid is a **prediction**, not data. The point of the benchmark is to confirm or refute
> each cell. Notice the honest trade-off: typed tools may be **weaker** on simple L1 questions that no tool
> was designed for. A good benchmark should surface results like that.

### Fairness controls

| Control | How it's enforced |
|---|---|
| 🧊 Same model, same temperature (0) | One `MODEL` setting for every tier |
| 📝 Same question text | One shared question list |
| ✅ Same ground truth | SQL over governed tables, computed at run time |
| 🧾 Same output contract | Every tier returns the same Pydantic `BenchmarkResponse` |
| 🚫 Limited answer leakage | Worked examples use held-out brands (one category overlap is being removed) |
| ⚙️ Infrastructure ≠ reasoning | Rate-limited calls are recorded as **not run**, never as wrong *(rolling out)* |

---

## 8. 📊 What we measure

Every answer is stored with its **exact SQL or tool call**, so each number below can be traced back
to what the agent actually did.

| # | Metric | Question it answers | How it's computed | Status |
|:--:|---|---|---|:--:|
| 1 | 🎯 **Accuracy** | Did it get the right answer? | Numbers within **±2%** of ground truth; entities must match | ✅ |
| 2 | 🤫 **Silent-error rate** | How often is it **confidently wrong**? | Wrong answer **and** no execution error | 🔄 |
| 3 | 💥 **Execution-error rate** | How often does it fail visibly? | Invalid SQL, tool error, unparseable output | ✅ |
| 4 | 🪙 **Tokens per question** | How much context does it need? | Prompt + completion tokens across all calls | ✅ |
| 5 | ⏱️ **Latency** | How long does it take? | End-to-end time, excluding rate-limit waits | ✅ |
| 6 | 💲 **Cost per correct answer** | What does a *right* answer cost? | Total token cost ÷ correct answers | 📝 |
| 7 | 🔁 **Consistency** | Same question, same answer? | Agreement across repeated runs | 📝 |
| 8 | 🗣️ **Paraphrase robustness** | Does rewording change the answer? | Accuracy across paraphrased versions of each question | 📝 |

<sub>✅ measured today · 🔄 derivable from current runs, rolling out · 📝 planned</sub>

> 💡 **The metric that matters most is the silent-error rate.** An agent that fails visibly is an
> inconvenience. An agent that's **confidently wrong** goes into a board deck. Data modeling is
> expected to reduce that number in particular.

---

## 9. 🔬 Early results

> ⚠️ **Preliminary.** The first sweep hit API rate limits. Only **3 of the 10 questions** finished on
> every tier. The full run is under way. Read this as an early signal, not a conclusion.

```text
  Correct answers on completed runs (BI_01–BI_03, level L2)

  🥉 Tier 1 · Raw logs            █████░░░░░░░░░░   1 / 3
  🥈 Tier 2 · Semantic layer      ███████████████   3 / 3
  🕸️ Tier 3 · Ontology            ███████████████   2 / 2   (1 run rate-limited)
  🧠 Tier 4 · Ontology + knowledge ███████████████   3 / 3
```

### 🎞️ Replay: what a silent error looks like

> **Question (L2):** *"What is the total purchase revenue for known brands in electronics, excluding bot traffic?"*

<table>
<tr><th>🥉 Tier 1 invents a definition</th><th>🥈 Tier 2 uses the governed one</th></tr>
<tr>
<td>

```sql
SELECT SUM(price)
FROM bronze_events
WHERE event_type = 'purchase'
  AND category_code LIKE 'electronics%'
  AND user_session NOT IN (
      SELECT user_session
      FROM bronze_events
      GROUP BY user_session
      HAVING COUNT(*) > 100)  -- 🤔 invented
-- (abridged)
```

</td>
<td>

```sql
SELECT SUM(session_revenue)
FROM silver_sessions
WHERE is_bot_suspect = false  -- ✅ governed
  AND purchase_count > 0
  AND LOWER(primary_category) = 'electronics'
  AND LOWER(primary_brand) != 'unknown'
-- (abridged)
```

</td>
</tr>
<tr>
<td align="center"><b>$175.8M</b> ❌ <i>(+2.6%)</i></td>
<td align="center"><b>$172.8M</b> ✅ <i>(within ±2%)</i></td>
</tr>
</table>

Tiers 3 and 4 called `get_category_revenue_and_funnel('electronics')` → **$171.4M** ✅, an exact match.

```text
  Ground truth   $171.4M  ┃
  Tier 3 / 4     $171.4M  ┃ ✅ exact
  Tier 2         $172.8M  ┃━ ✅ within tolerance
  Tier 1         $175.8M  ┃━━━━━━━ ❌ off by $4.4M, and nothing flagged it
```

> **That's the thesis in one example.** The raw agent's SQL is *reasonable*, and a reviewer might
> approve it. But it contains a **made-up business definition**, and the answer is **$4.4M off with no
> error and no warning.** The modeled tiers had nothing to make up, because **the definition was
> already in the data.**

---

## 10. 🚀 Run it yourself

<details>
<summary><b>📦 Open-source dependencies</b></summary>

<br/>

| Package | Role | License |
|---|---|---|
| **PySpark** (Apache Spark) | Ingestion, sessionization, window functions | Apache 2.0 |
| **Delta Lake** | ACID tables for every layer | Apache 2.0 |
| **Pydantic v2** | Typed contracts for LLM outputs and ontology edges | MIT |
| **NetworkX** | In-memory ontology graph and traversal | BSD-3 |
| **openai** (client) | Talks to any OpenAI-compatible LLM endpoint | Apache 2.0 |
| **pandas / matplotlib** | Results and charts | BSD-3 / PSF-based |
| *(pure Python)* | TF-IDF retriever for Tier 4, no extra dependency | — |

</details>

<details>
<summary><b>🛠️ Steps</b></summary>

<br/>

**You need:** any Spark 3.5 + Delta Lake environment (the reference runs use a hosted notebook
workspace) and an API key for an OpenAI-compatible LLM endpoint.

```bash
pip install -r requirements.txt
```

1. **Data:** download `2019-Oct.csv` from [Kaggle](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store) and gzip it
2. **Point notebook 01 at it** (the reference path is `/Volumes/workspace/default/raw_events/`; change it to your storage)
3. **Run in order:**
   `01_bronze_ingestion` → `02_silver_sessionization` → `03_ontology_and_sampling` → `04_benchmark_and_plots_new`
4. **API key:** pass it at run time (the reference notebook uses a widget). Never commit it.

**Porting off the reference host** takes three small swaps: the input path, the three-part table names
(`workspace.default.*` → your catalog or schema), and the notebook widget used for the API key.

Notebook outputs are committed on purpose, so **every number in this README can be traced to a cell output.**

</details>

<details>
<summary><b>🗂️ Repository layout</b></summary>

<br/>

```text
.
├── README.md                              ← you are here
├── Analytics_Data_Modeling_for_AI_Agents.md  ← research-paper write-up
├── requirements.txt                       open-source dependencies
├── notebooks/
│   ├── 01_bronze_ingestion.ipynb          🥉 CSV → Delta, raw-data audit
│   ├── 02_silver_sessionization.ipynb     🥈 sessions, bots, funnel outcomes
│   ├── 03_ontology_and_sampling.ipynb     🕸️ graph edges + 3,000-session sample
│   ├── 04_benchmark_and_plots_new.ipynb   ⚖️ four-tier benchmark + charts
│   └── 04_benchmark_and_plots.ipynb       (earlier version)
└── src/
    ├── schemas.py                         Pydantic contracts
    ├── agents.py                          the four tiers + graph engine
    └── golden_queries.py                  worked-example bank + TF-IDF retriever
```

</details>

---

## 11. 🛣️ Roadmap

```mermaid
flowchart LR
    A["✅ <b>Build</b><br/>42.4M events ingested<br/>9.4M sessions modeled<br/>ontology + sample"] --> B["✅ <b>Harness</b><br/>4 tiers<br/>10-question suite<br/>SQL ground truth"]
    B --> C["🔄 <b>Run</b><br/>rate-limit-safe runs<br/>complete v0.1"]
    C --> D["📝 <b>Scale</b><br/>50 questions L1–L5<br/>repeated runs<br/>paraphrases"]
    D --> E["📝 <b>Generalize</b><br/>2nd LLM<br/>2nd month<br/>2nd case study"]

    style A fill:#54A24B,color:#fff
    style B fill:#54A24B,color:#fff
    style C fill:#F58518,color:#fff
    style D fill:#A8A9AD,color:#000
    style E fill:#A8A9AD,color:#000
```

- [x] 🥉 Ingest and audit **42,448,764** raw events
- [x] 🥈 Model **9,437,480** sessions with bot flags and funnel outcomes
- [x] 🕸️ Build the ontology and a **3,000-session** stratified sample
- [x] ⚖️ Four tiers, a 10-question suite, deterministic ground truth
- [ ] 🛡️ Rate-limit-safe, resumable runs, then complete v0.1
- [ ] 🪜 Grow to **50 questions** across levels L1–L5 (10 per level)
- [ ] 🔁 Repeated runs and paraphrases for consistency and robustness metrics
- [ ] 🏷️ Structured intent tagging of the 3,000-session sample with Pydantic contracts
- [ ] 🌍 Second LLM, second month (Nov 2019), and a second case study beyond e-commerce

---

<div align="center">

### 💬 The takeaway this project is built to test

## *The model writes the SQL.*
## *The data model decides what it means.*

<br/>

**Vamshi Medisetty** · Data engineer · 10+ years building clickstream pipelines and behavioral data models

📄 Full write-up: [Analytics Data Modeling for AI Agents](Analytics_Data_Modeling_for_AI_Agents.md)

<sub>Data: REES46 eCommerce behavior data (Oct 2019) via
[Kaggle](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store). Raw data is not
redistributed. Please credit REES46 if you reuse it.</sub>

⭐ **If this changed how you think about AI and data modeling, star the repo.**

</div>
