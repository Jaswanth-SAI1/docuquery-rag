# Week 1 Baseline RAG — Failure Analysis

**System Tested:** v0.1 Pure Python RAG (`PyMuPDF` + 500-char overlapping chunker + `gemini-embedding-001` + NumPy cosine similarity, `top_k=3` + `gemini-3.5-flash-lite`)  
**Test Document:** Signals & Systems Lecture Slides (76 pages, 81 chunks)

## Summary of Results
- **Passed:** Single-fact lookups (`What is the Duality property?`, `formula for DTFT`), two-page comparisons (`periodic vs aperiodic`), and out-of-document refusal traps (`Z-transform`, `Laplace transform`, `who is Fourier`).
- **Failed:** Broad aggregation queries, exact-keyword/formula lookups across multiple transforms, visual/plot queries, score separation for irrelevant queries, and 2D math equation extraction.

---

## Failure 1: Incomplete Answer on Broad Aggregation Query
- **Query:** `list all properties of the fourier transform covered in these slides`
- **Expected:** Complete list of Fourier Transform properties across the deck (Linearity, Time Shifting, Frequency Shifting, Duality, Convolution, Parseval's, etc.).
- **Retrieved:** `Page 42 (0.77)`, `Page 40 (0.76)`, `Page 26 (0.75)`
- **Bot Output:** Listed only **Linearity** (Page 26) and **Convolution** (Pages 40, 42), missing Duality (confirmed present on Pages 36 & 76) and all other properties.
- **Failure Stage:** **Retrieval (`top_k` bottleneck)**
- **Root Cause:** `top_k=3` physically caps the LLM to seeing at most 3 chunks. Because properties are spread across 10+ slides, the LLM never saw the other pages.
- **Week 2 Fix:** Increase initial retrieval pool (`top_k=15–20`) and use a Cross-Encoder Reranker to select the best 6–8 diverse chunks.

---

## Failure 2: Partial Recall on Exact-Term / Structural Query
- **Query:** `what is the transform that has summation in it's formula`
- **Expected:** Both DTFT and Fourier Series (CTFS/DTFS), since Page 3 explicitly notes periodic signals use a sum and Page 76 references DTFS/CTFS.
- **Retrieved:** `Page 68 (0.66)`, `Page 60 (0.64)`, `Page 56 (0.64)`
- **Bot Output:** Returned only DTFT (Page 56).
- **Failure Stage:** **Retrieval (Dense-only search)**
- **Root Cause:** Dense embeddings match broad semantic similarity rather than exact lexical terms like `"sum"` or `"summation"`, causing slides with explicit sum definitions (e.g., Page 3) to rank outside the top 3.
- **Week 2 Fix:** Implement Hybrid Search combining BM25 (exact keyword scoring) + Dense Vector Search via Reciprocal Rank Fusion (RRF).

---

## Failure 3: Complete Blindness to Plots and Graphs
- **Queries:** `plot sinc function` and `what is the graph of X(jw)`
- **Expected:** Description of the sinc waveform / frequency spectrum plot shown on the slides.
- **Retrieved:** `Page 17 (0.77)`, `Page 16 (0.64)`, `Page 49 (0.62)` for sinc; `Page 13 (0.73)`, `Page 31 (0.73)`, `Page 12 (0.72)` for `X(jw)`.
- **Bot Output:** `I cannot find this in the document.` (for both queries)
- **Failure Stage:** **Parsing (Text-only extractor)**
- **Root Cause:** Retrieval located the exact pages containing the plots (high similarity scores of `0.77` and `0.73` from nearby slide titles/captions), but `PyMuPDF.get_text()` extracts only text—completely discarding embedded images, axes, and curves.
- **Planned Fix:** Document as a text-only limitation for v1; explore layout-aware / multimodal parsing (e.g., Docling or vision-LLM figure captioning) in later iterations.

---

## Failure 4: Poor Score Calibration on Out-of-Domain Queries
- **Queries:** `explain the z transform region of convergence`, `what is laplace transform`, `who is laplace`
- **Expected:** Retrieval should recognize that no chunk is relevant and short-circuit before calling the LLM.
- **Retrieved:** `Page 60 (0.71)` for Z-transform; `Page 12 (0.64)` for Laplace; `Page 12 (0.55)` for `who is laplace`.
- **Bot Output:** Correctly replied `I cannot find this in the document.` (saved by the system prompt).
- **Failure Stage:** **Retrieval (Uncalibrated cosine similarity)**
- **Root Cause:** High-dimensional embeddings assign surprisingly high baseline cosine scores (`0.55–0.71`) even to irrelevant queries—especially in-domain traps sharing words like `"transform"`. There is no clean threshold between a weak valid match (`0.64` on DTFT summation) and an invalid query (`0.71` on Z-transform), forcing unnecessary LLM calls.
- **Week 2 Fix:** Add a Cross-Encoder Reranker that scores `(query, chunk)` pairs jointly and produces sharp, calibrated relevance scores to filter out junk chunks before generation.

---

## Failure 5: Corrupted Mathematical Equations and Symbols
- **Observed On:** Page 9 (`Chunk 8` and `Chunk 9`) during ingestion inspection.
- **Expected:** Clean integral equation for Fourier coefficients $a_k$ and transform $X(j\omega)$.
- **Extracted Text:** Broken glyph characters (`x(t)` with replacement glyphs, `T s`), misplaced integral limits (`+∞` and `-∞` split onto disconnected lines), and fractured fractions.
- **Failure Stage:** **Parsing (2D math layout & custom PDF fonts)**
- **Root Cause:** Standard PDF text extraction reads character streams linearly and cannot reconstruct 2D mathematical notation (fractions, integral bounds, subscripts) or non-standard math font encodings.
- **Planned Fix:** Evaluate layout-aware PDF parsers (e.g., Docling / Marker) that export structured Markdown and LaTeX equations.