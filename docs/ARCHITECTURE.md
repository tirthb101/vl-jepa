# Architecture

How this repository implements [VL-JEPA (arXiv:2512.10942v2)](https://arxiv.org/abs/2512.10942), from pixels to answer.
To run it, see [RUNNING.md](RUNNING.md).

1. [The idea](#1-the-idea)
2. [The whole model](#2-the-whole-model)
3. [X-Encoder](#3-x-encoder-pixels-to-visual-tokens)
4. [Query encoder](#4-query-encoder-text-to-query-tokens)
5. [Predictor](#5-predictor-the-core-of-vl-jepa)
6. [Y-Encoder](#6-y-encoder-text-into-the-shared-space)
7. [Y-Decoder](#7-y-decoder-embedding-back-to-text)
8. [How each task uses the model](#8-how-each-task-uses-the-model)
9. [Streaming and selective decoding](#9-streaming-and-selective-decoding)
10. [Where weights come from, and when the pipeline refuses](#10-where-weights-come-from-and-when-the-pipeline-refuses)
11. [Memory and execution](#11-memory-and-execution)
12. [Code map](#12-code-map)
13. [Paper versus this implementation](#13-paper-versus-this-implementation)

In all diagrams: **blue** is a pretrained backbone used as released, **green** has trained VL-JEPA weights
(from a community checkpoint), **red dashed** has no trained weights anywhere, **grey** is data.

---

## 1. The idea

A classical vision-language model generates its answer token by token. VL-JEPA instead predicts, in one forward pass,
the *embedding* of the answer. Text is only produced if someone needs to read it.

```mermaid
flowchart LR
    subgraph classic["Classical VLM"]
        direction LR
        a1["video + question"] --> a2["LLM"] --> a3["token 1, token 2, token 3 ..."]
    end
    subgraph vljepa["VL-JEPA"]
        direction LR
        b1["video + question"] --> b2["predictor<br/>one pass"] --> b3["answer embedding<br/>1536 numbers"]
        b3 --> b4["compare with<br/>candidate texts"]
        b3 -.->|"only when needed"| b5["decode to text"]
    end
    classic ~~~ vljepa
```

Two consequences shape this codebase:

- Classification, retrieval and multiple-choice questions need **no text generation**, only a cosine similarity.
- On video, embeddings can be produced continuously and decoded **only when the meaning changes** (section 9).

## 2. The whole model

Shapes are for one clip of `T` frames at 256 x 256, with a query of `Lq` tokens.

```mermaid
flowchart TB
    video[/"image or video<br/>(1, T, 3, 256, 256)"/]:::data
    query[/"query text<br/>optional"/]:::data
    cand[/"candidate texts"/]:::data

    video --> X["<b>X-Encoder</b><br/>V-JEPA 2 ViT-L, frozen<br/>303.9M parameters"]:::backbone
    X --> SV[/"visual tokens<br/>(1, 128·T, 1024)"/]:::data
    query --> Q["<b>Query encoder</b><br/>Llama-3.2-1B tokenizer + token table<br/>262.7M parameters"]:::trained
    Q --> SQ[/"query tokens<br/>(1, Lq, 2048)"/]:::data

    SV --> P["<b>Predictor</b><br/>last 8 layers of Llama-3.2-1B, bidirectional<br/>491.8M parameters"]:::trained
    SQ --> P
    P --> SY[/"predicted embedding<br/>(1, 1536), unit length"/]:::data

    cand --> Y["<b>Y-Encoder</b><br/>EmbeddingGemma-300M<br/>304.0M parameters"]:::trained
    Y --> SC[/"candidate embeddings<br/>(N, 1536), unit length"/]:::data

    SY --> cos(("cosine"))
    SC --> cos
    cos --> rank[/"ranked labels, answers or videos"/]:::data
    SY -.-> D["<b>Y-Decoder</b><br/>this project's design<br/>88.7M parameters, untrained"]:::missing
    D -.-> text[/"text"/]:::data

    classDef backbone fill:#cfe2ff,stroke:#2a5db0,color:#10233f
    classDef trained fill:#d3f0dc,stroke:#2b8a4b,color:#0f2f1b
    classDef missing fill:#fbdcdc,stroke:#c03535,color:#4a1212,stroke-dasharray:6 4
    classDef data fill:#f1f3f5,stroke:#868e96,color:#212529
```

Every arrow is one of four calls on [`VLJEPA`](../vljepa/models/vl_jepa.py): `encode_vision`, `predict`, `encode_text`,
`decode`.

### Tensor trace

Printed by `--mode validate --architecture-validation --num-frames 8 --debug`:

| Stage | Shape | Precision |
|---|---|---|
| Input pixels | (1, 8, 3, 256, 256) | float32 |
| Visual tokens | (1, 1024, 1024) | float16 |
| Query embeddings (5 tokens) | (1, 5, 2048) | float16 |
| Visual tokens after projection | (1, 1024, 2048) | float16 |
| Joint sequence | (1, 1029, 2048) | float16 |
| Pooled | (1, 2048) | float32 |
| Predictor output | (1, 1536) | float16 |
| Shared space, normalized | (1, 1536) | float32 |
| Y-Encoder hidden states (13 tokens) | (2, 13, 768) | bfloat16 |
| Y-Encoder output | (2, 1536) | bfloat16 |

## 3. X-Encoder: pixels to visual tokens

[`vljepa/models/vision_encoder.py`](../vljepa/models/vision_encoder.py), [`vljepa/utils/preprocessing.py`](../vljepa/utils/preprocessing.py)

```mermaid
flowchart LR
    v[/"video file"/]:::data --> s["pick T frames,<br/>evenly spaced"]
    i[/"image file"/]:::data --> r["repeat the image<br/>T times"]
    s --> t["resize shortest edge<br/>center crop 256<br/>normalize"]
    r --> t
    t --> p["cut into tubelets<br/>2 frames x 16 x 16 pixels"]
    p --> e["24 transformer layers<br/>rotary positions in<br/>time, height, width"]:::backbone
    e --> o[/"all tokens kept<br/>T/2 x 16 x 16 = 128·T"/]:::data

    classDef backbone fill:#cfe2ff,stroke:#2a5db0,color:#10233f
    classDef data fill:#f1f3f5,stroke:#868e96,color:#212529
```

| Frames T | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| Visual tokens | 512 | 1024 | 2048 | 4096 |

- `T` must be even, because one token covers two frames.
- Tokens are **not pooled**. The predictor sees all of them.
- V-JEPA 2 ships with its own predictor, for masked video. It is unrelated to VL-JEPA's and is discarded on load.

## 4. Query encoder: text to query tokens

[`vljepa/models/query_encoder.py`](../vljepa/models/query_encoder.py), [`vljepa/utils/tokenization.py`](../vljepa/utils/tokenization.py)

Only Llama's tokenizer and its embedding table are used: no transformer layer runs here. The predictor does the
understanding.

| Situation | Result |
|---|---|
| Normal query | begin-of-text token + words, at most 512 tokens |
| Batch with different lengths | shorter rows padded on the right; the mask is `False` there |
| Query-free (`--query-free`) | zero query tokens: the predictor sees only the video |

## 5. Predictor: the core of VL-JEPA

[`vljepa/models/predictor.py`](../vljepa/models/predictor.py)

```mermaid
flowchart TB
    SV[/"visual tokens (B, Nv, 1024)"/]:::data --> VP["visual projection<br/>linear 1024 → 2048"]:::trained
    SQ[/"query tokens (B, Lq, 2048)"/]:::data --> C
    VP --> C["concatenate: visual first, then query<br/>(B, Nv + Lq, 2048)"]
    C --> L
    M["attention mask:<br/>all positions except padding"] --> L
    R["rotary positions<br/>0 ... Nv + Lq − 1"] --> L
    subgraph L["8 Llama layers, originally layers 8 to 15 of 16"]
        direction TB
        h["hidden states"] --> n1["RMSNorm"] --> at["self-attention<br/><b>not causal</b>"] --> add1(("+"))
        h -->|residual| add1
        add1 --> n2["RMSNorm"] --> ff["SwiGLU MLP"] --> add2(("+"))
        add1 -->|residual| add2
    end
    style L fill:#eefaf1,stroke:#2b8a4b,color:#0f2f1b
    L --> N["final RMSNorm"]:::trained
    N --> PO["mean over non-padding tokens<br/>summed in float32"]
    PO --> OP["output projection<br/>linear 2048 → 1536"]:::trained
    OP --> NO["scale to unit length"]
    NO --> SY[/"predicted embedding (B, 1536)"/]:::data

    classDef trained fill:#d3f0dc,stroke:#2b8a4b,color:#0f2f1b
    classDef data fill:#f1f3f5,stroke:#868e96,color:#212529
```

### Attention: what each token may look at

Llama was trained to look only backwards. The predictor removes that restriction, so visual tokens can also react to the
question that comes after them.

![Left: Llama's causal mask, where each token sees only itself and earlier tokens. Right: the VL-JEPA predictor, where every token sees every visual and query token but never padding.](images/attention-mask.svg)

> **A trap when modifying this file.** In `transformers`, passing no mask to a Llama layer silently turns causal
> attention *on*. The predictor therefore sets `is_causal = False` on every layer.
> `test_predictor_attends_in_both_directions` guards this, and a second test proves that it would notice.

## 6. Y-Encoder: text into the shared space

[`vljepa/models/text_encoder.py`](../vljepa/models/text_encoder.py)

```mermaid
flowchart LR
    t[/"texts"/]:::data --> k["Gemma tokenizer<br/>at most 512 tokens"] --> g["EmbeddingGemma-300M<br/>24 layers, bidirectional"]:::trained
    g --> m["mean over<br/>non-padding tokens"] --> p["linear<br/>768 → 1536"]:::trained --> n["scale to<br/>unit length"] --> o[/"(N, 1536)"/]:::data
    o --> c[("disk cache")]

    classDef trained fill:#d3f0dc,stroke:#2b8a4b,color:#0f2f1b
    classDef data fill:#f1f3f5,stroke:#868e96,color:#212529
```

- Predictor and Y-Encoder were trained **together**, with a contrastive (InfoNCE) loss. Their outputs are comparable only
  when both come from the same checkpoint.
- Runs in bfloat16, because EmbeddingGemma does not support float16.
- Candidate embeddings are cached in `outputs/cache/`, keyed by checkpoint, precision and the exact list of texts.

## 7. Y-Decoder: embedding back to text

[`vljepa/models/text_decoder.py`](../vljepa/models/text_decoder.py)

**The paper does not describe this component.** It says that the decoder is lightweight and not involved in the main
training phase, and no weights are released. What follows is this project's own design. It is **untrained**.

```mermaid
flowchart LR
    e[/"embedding (B, 1536)"/]:::data --> p["linear map to<br/>8 prefix vectors<br/>(B, 8, 512)"]:::missing
    p --> l["small causal LM<br/>4 layers, width 512"]:::missing
    l --> g["greedy generation"] --> t[/"text"/]:::data

    classDef missing fill:#fbdcdc,stroke:#c03535,color:#4a1212,stroke-dasharray:6 4
    classDef data fill:#f1f3f5,stroke:#868e96,color:#212529
```

An off-the-shelf LLM cannot replace it: no LLM has seen this embedding space, so the linear map has to be learned. To use
a different design, subclass `TextDecoder` and change one line in `FACTORIES`.

## 8. How each task uses the model

| Task | Video goes through | Text goes through | Result |
|---|---|---|---|
| `image-features`, `video-features` | X-Encoder | - | visual tokens |
| `embed` | X-Encoder, predictor | query encoder | embedding |
| `classify` | X-Encoder, predictor | labels → Y-Encoder | labels ranked by cosine |
| `vqa` with candidates | X-Encoder, predictor | question → query encoder, answers → Y-Encoder | answers ranked by cosine |
| `retrieve` | every video: X-Encoder, predictor | search text → Y-Encoder | videos ranked by cosine |
| `caption`, open `vqa` | X-Encoder, predictor, Y-Decoder | prompt or question → query encoder | generated text |
| `streaming` | every window: X-Encoder, predictor | labels → Y-Encoder | timeline |

In retrieval, the search text goes to the **Y-Encoder**, not to the predictor. The predictor receives a captioning
prompt, and so predicts what a description of each video would mean:

```mermaid
sequenceDiagram
    participant U as You
    participant P as Pipeline
    participant X as X-Encoder
    participant R as Predictor
    participant Y as Y-Encoder
    U->>P: retrieve "a train arrives at a station"
    P->>Y: search text
    Y-->>P: text embedding
    loop every video
        P->>X: sampled frames
        X-->>P: visual tokens
    end
    loop every video
        P->>R: visual tokens + "Describe the video."
        R-->>P: predicted caption embedding
    end
    P-->>U: videos sorted by cosine similarity
```

## 9. Streaming and selective decoding

[`vljepa/pipeline/streaming.py`](../vljepa/pipeline/streaming.py), [`vljepa/pipeline/selective_decoding.py`](../vljepa/pipeline/selective_decoding.py)

A window of `T` frames slides over the video. Each window gives one embedding. A decode happens only when recent
embeddings disagree with each other.

```mermaid
flowchart TB
    f[/"new frame"/]:::data --> b["window of the last T frames"]
    b --> e["X-Encoder + predictor"]:::trained
    e --> z[/"embedding"/]:::data
    z --> v["change score:<br/>variance of the last 4 embeddings"]
    v --> q{"first window,<br/>or score above threshold<br/>and 1 s since last decode?"}
    q -->|no| s["smooth, keep in the stream"]
    q -->|yes| r["if a change: restart smoothing,<br/>so old and new scene do not mix"]
    r --> d["read out:<br/>nearest candidate, or Y-Decoder"]
    d --> o[/"timeline entry"/]:::data
    s --> f
    o --> f

    classDef trained fill:#d3f0dc,stroke:#2b8a4b,color:#0f2f1b
    classDef data fill:#f1f3f5,stroke:#868e96,color:#212529
```

A real run on `examples/sample.mp4`, four 8-second scenes joined together, with the local configuration:

![Change score over time for sample.mp4. The score stays below about 0.1 within scenes and rises above 0.2 around each of the three cuts. Decodes happen at the start and near each cut.](images/selective-decoding.svg)

61 windows needed 5 decodes. The extra one near 24 s came from a window that straddled the cut. The threshold of 0.12
was chosen by looking at this very video, so expect to tune it on yours.

| Setting (`streaming.*`) | Meaning |
|---|---|
| `sample_fps`, `stride_frames` | how often frames are taken, and how often a window is evaluated |
| `smoothing`: `mean`, `ema`, `none` | what the readout receives |
| `detector`: `variance` or `cosine` | paper's suggestion, or distance to the last decoded embedding |
| `variance_threshold`, `cosine_threshold` | higher means fewer decodes |
| `min_interval_s` | shortest time between two decodes |

**Offline alternative.** With `--segments N`, the finished stream is also split into N parts by merging neighbouring
windows with the least increase in variance (Ward clustering). This is the procedure the paper evaluates in Sec. 4.6. It
needs the whole video, so it cannot run live.

## 10. Where weights come from, and when the pipeline refuses

[`vljepa/utils/checkpoint_manager.py`](../vljepa/utils/checkpoint_manager.py)

```mermaid
flowchart TB
    t["task requested"] --> m{"run mode?"}
    m -->|"architecture"| a["fill missing parts with seeded random weights"]:::missing
    a --> aw["run; mark the output as meaningless"]:::missing
    m -->|"pretrained"| c{"every needed component<br/>trained?"}
    c -->|no| x["refuse and list the reasons<br/>exit code 3"]:::missing
    c -->|yes| k{"does the manifest<br/>list this task?"}
    k -->|no| x
    k -->|yes| r["run; output says which<br/>weights were used"]:::trained

    classDef trained fill:#d3f0dc,stroke:#2b8a4b,color:#0f2f1b
    classDef missing fill:#fbdcdc,stroke:#c03535,color:#4a1212,stroke-dasharray:6 4
```

| Component | Current source | Status |
|---|---|---|
| X-Encoder | `facebook/vjepa2-vitl-fpc64-256` | official |
| Query encoder, predictor, Y-Encoder | `cun-bjy/open-vljepa` | community, not Meta's |
| Y-Decoder | none | random, structural tests only |

The feature tasks need only the X-Encoder, so they skip the manifest question. Sources, run modes and the manifest
format: [WEIGHTS.md](WEIGHTS.md).

## 11. Memory and execution

[`vljepa/utils/device_manager.py`](../vljepa/utils/device_manager.py)

Nothing is loaded until a task needs it.

```mermaid
sequenceDiagram
    participant T as Task
    participant M as VLJEPA
    participant R as System RAM
    participant G as GPU
    T->>M: encode_vision(frames)
    M->>R: load X-Encoder (first use only)
    M->>G: move X-Encoder
    G-->>M: visual tokens
    Note over G: resident: it stays<br/>sequential: it moves back to RAM
    T->>M: predict(tokens, query)
    M->>R: look up query tokens (table stays in RAM)
    M->>G: move predictor
    G-->>M: predicted embedding
```

| Component | Weights | Precision | Runs on |
|---|---|---|---|
| X-Encoder | 0.57 GiB | float16 | GPU |
| Query encoder | 0.49 GiB | float16 | CPU: it is only a lookup |
| Predictor | 0.92 GiB | float16 | GPU |
| Y-Encoder | 0.57 GiB | bfloat16 | GPU |
| Y-Decoder | 0.17 GiB | float16 | GPU |

Measured on an RTX 3050 Ti Laptop GPU (4 GB): 1.52 GiB peak for streaming with 4 frames, 2.24 GiB with everything
loaded. On an NVIDIA L40S, one 8-frame clip peaks at 2.14 GiB and takes 44 ms without video decoding; see
[PROFILING.md](PROFILING.md).

## 12. Code map

```mermaid
flowchart TB
    main["main.py<br/>command line"] --> inf["vljepa/pipeline/inference.py<br/>one method per task"]
    main --> val["vljepa/pipeline/validation.py<br/>stage-by-stage checks"]
    inf --> str["vljepa/pipeline/streaming.py"]
    str --> sel["vljepa/pipeline/selective_decoding.py"]
    inf --> vl["vljepa/models/vl_jepa.py<br/>lazy loading, four operations"]
    str --> vl
    vl --> comps["vljepa/models/<br/>vision_encoder · query_encoder · predictor<br/>text_encoder · text_decoder"]
    comps --> ck["vljepa/utils/checkpoint_manager.py<br/>which weights, which tasks"]
    vl --> dev["vljepa/utils/device_manager.py<br/>placement, precision"]
    inf --> pre["vljepa/utils/preprocessing.py"]
    cfg["configs/local.yaml<br/>configs/cluster.yaml"] -.-> main
```

| I want to change... | Edit |
|---|---|
| one model component | its file in `vljepa/models/`, then its line in `FACTORIES` (`vljepa/models/vl_jepa.py`) |
| which layers form the predictor | `model.predictor_layers`; needs weights trained that way |
| when decoding happens | `vljepa/pipeline/selective_decoding.py` |
| where components run, or their precision | `hardware` section of the config |
| which trained weights are used | `vl_jepa_checkpoint` in the config, plus a `manifest.json` |

## 13. Paper versus this implementation

| Topic | Paper | Here |
|---|---|---|
| X-Encoder | frozen V-JEPA 2 ViT-L, 256² | same |
| Predictor | last 8 layers of Llama-3.2-1B, 490M trainable, no causal mask | same, 491.8M |
| Order of tokens | query after visual | same |
| Pooling | average over non-padding | same |
| Y-Encoder | EmbeddingGemma-300M, at most 512 tokens, linear head | same; mean pooling is our reading |
| Shared space | 1536 dimensions | same |
| Query padding | padded, up to 512 tokens | only to the longest in the batch; tests show the same result |
| Final norm, position numbering | not specified | Llama's norm kept; one running index |
| Y-Decoder | "lightweight", no details | our design, untrained |
| Change detection | variance threshold suggested, no value | implemented; threshold needs tuning |
| Trained weights | not released | community checkpoint, far less training |

### Choices the paper leaves open, and deviations

1. **Y-Decoder.** The paper says only that it is "lightweight" and "not involved during the main training phase"; v2
   has no appendix, architecture or training recipe for it. `PrefixDecoder` (a linear map to 8 prefix vectors for a small
   causal LM) is this project's own design behind a replaceable interface. It is untrained.
2. **Y-Encoder precision** is bfloat16, not FP16: EmbeddingGemma does not support float16 activations.
3. **Y-Encoder pooling** is a mean over non-padding tokens plus one linear layer, without EmbeddingGemma's own two
   dense layers. The paper mentions only "a linear projection head"; the community checkpoint does the same.
4. **Final norm and positions.** Llama's final RMSNorm is kept, and one rotary position is assigned per element of the
   sequence [visual, query]. The paper does not specify either; the checkpoint was trained this way.
5. **Padding** goes only to the longest query in the batch, not always to 512. Tests show the result is identical;
   `model.pad_queries_to_max` restores fixed-length padding.
6. **Resizing.** 256 for the community checkpoint (its training setting), 292 then center crop for plain V-JEPA 2.
7. **Online change detection.** The paper suggests average pooling and a local-variance threshold but gives no values.
   Thresholds in the config are starting points to tune. The clustering procedure it actually evaluates (Sec. 4.6)
   needs the whole stream, and is available as `--segments N`.
