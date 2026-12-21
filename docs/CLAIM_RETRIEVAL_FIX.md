# Claim-level evidence retrieval

## Why the hybrid retrieval step is needed

A dense top-k search can return broad passages about a topic while missing the one sentence that states an exact date, name, or number. The source article may contain the fact even when the first semantic results do not.

The Apollo 11 example in the bundled corpus illustrates this: one chunk contains the July 16–24, 1969 mission date range, and a nearby chunk describes the crew returning to Earth on July 24. Looking at one chunk alone can lose useful context.

## What the verifier does

1. **Semantic search:** oversamples vector-search results so paraphrased evidence has a chance to enter the candidate pool.
2. **Keyword retrieval:** searches a cached inverted index of the chunk metadata instead of rescanning every chunk for every claim. It gives useful weight to names, dates, and numbers.
3. **Date matching:** treats month/day/year as one date constraint, so a different day in the same month does not receive the same date match.
4. **Answer-passage reuse:** keeps question-level retrieved passages as candidates for claims from the generated answer.
5. **Adjacent context:** can include one nearby chunk from the same document section when it helps preserve a fact split across chunk boundaries.
6. **NLI decision:** sends selected evidence to the configured verifier. Lexical matches never mark a claim `SUPPORTED` or `CONTRADICTED` on their own.

The keyword index and article-section lookup are built once for a loaded vector index and reused during claim verification. The existing FAISS index does not need to be rebuilt for this optimization.

## Important limits

- The saved snapshot contains 59 English Wikipedia articles. Live mode can add up to three query-specific English Wikipedia pages, and users can paste optional source text for one run. This is broader than the original fixed examples, but it is not a whole-web search.
- A true fact can still be marked `NOT_FOUND` when the retrieved passages do not state it clearly or the source material does not cover the claim.
- User-provided source text is not independently authenticated. Review the original source before relying on it.
- The verifier is a model, not a human fact-checker. Check the displayed passage and source, especially for negation, numeric differences, and dates.

## Regression coverage

The automated tests include an Apollo 11 date-retrieval example and date matching checks. Run them from the project root:

```bash
pytest -q
```
