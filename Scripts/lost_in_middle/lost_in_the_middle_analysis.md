# Lost in the Middle: Literature Review and Project Analysis

**Scope:** One English research paper, the existing Qwen3 Map-Reduce runs, and the first-3,500-token baseline. This is a qualitative analysis, not a controlled measurement of positional bias.

## 1. Research question and conclusion

Does relevant information in the middle of the input become harder for a language model to use, and did chunking mitigate this problem in our experiment?

The summarization runs show that some facts were retained at the Map stage but omitted or distorted in the final summary. They do **not establish Lost in the Middle**, a U-shaped position effect, or its mitigation by either chunk size. The summarization runs did not move the same fact among beginning, middle, and end under controlled conditions. Three small retrieval tests did move synthetic facts between positions and found no accuracy drop. Omission in summarization can also result from output length, perceived importance, prompt wording, chunk boundaries, or compression.

## 2. What prior work says

- Liu et al. (2024), [Lost in the Middle: How Language Models Use Long Contexts](https://aclanthology.org/2024.tacl-1.9/), study how performance changes when relevant information appears at different positions, including multi-document question answering and key-value retrieval. In their settings, models often performed better when the relevant information occurred near the beginning or end than in the middle. This is an empirical tendency, not a guarantee for every model and task.
- [On Context Utilization in Summarization with Large Language Models](https://aclanthology.org/2024.acl-long.153/) investigates position bias specifically in summarization and considers hierarchical and incremental approaches. Chunking is a possible mitigation to test, not a guarantee of position-independent summaries.
- [On Positional Bias of Faithfulness for Long-form Summarization](https://aclanthology.org/2025.naacl-long.442/) investigates how position relates to summary faithfulness. Reordering tests are relevant because position can affect factual reliability as well as information selection.

## 3. Existing experiment

- Source: Moro et al., [Efficient Memory-Enhanced Transformer for Long-Document Summarization in Low-Resource Regimes](https://doi.org/10.3390/s23073542), 2023, CC BY 4.0. Working text: `data/document.txt`; reference abstract: `data/reference.txt`.
- Source length: 7,585 Qwen tokenizer tokens; model: `qwen3:4b-instruct-2507-q4_K_M`; Ollama 0.35.1; `num_ctx=4096`; temperature 0; seed 42.
- Baseline: beginning 3,500 source tokens, one summary. Map-Reduce: chunk maximum 1,000 (9 Map requests) or 500 (18 Map requests), followed by one Reduce request. The Map output limit was 384 tokens in the compared runs.
- Map requests are independent and see a chunk plus instructions, not previous chunks. Reduce sees ordered Map summaries and instructions, not the original document. Document position, position within a Map chunk, and position within the combined Reduce prompt are therefore distinct.
- Map and baseline prompts are different. Comparisons use one article, one reference, and one output per setting; runtime and variability were not measured.

## 4. Traceable examples

The source locations below are approximate token offsets from the beginning of the extracted document. Prefixes were counted with the Qwen tokenizer; tokenization across a boundary can differ slightly. Chunk numbers were regenerated from the current chunking code; the original Map JSON records chunk counts and summaries but not source text or a source hash, so a perfect reconstruction of the historical run is not independently guaranteed. Facts may be repeated elsewhere in the source; a late occurrence alone does not show that the baseline never saw an equivalent statement.

| Source fact and position | 1,000-token Map and final | 500-token Map and final | Baseline final |
|---|---|---|---|
| Beginning, ~0.1%: the introduction describes long-document summarization and memory constraints; the proposed memory-enhanced chunk-based approach follows early in the introduction. | Map and final include the general problem and approach. | Map and final include the general problem and approach. | Includes the general problem and approach. |
| ~40.3%: the evaluation section describes full-training experiments on GOVREPORT and PUBMED; BILLSUM is used for few-shot learning. | Map 4 names all three datasets; final also names them, but does not distinguish which setting belongs to each. | Map 7 incorrectly attributes both full and few-shot settings to GOVREPORT and PUBMED; Map 8 correctly mentions BILLSUM sampling. Final names all three without that distinction. | Names all three and both settings without assigning a setting to each dataset. |
| ~70.1%: permitting backpropagation across earlier chunks produced a performance drop in the authors' ablation. | Map 6 captures the direction. Final mentions ablations generally, not this specific finding. | Map 13 captures the direction. Final mentions ablations generally, not this specific finding. | Mentions gradient stopping, but not this ablation result. |
| ~90.1% onward: human evaluation; Table 7 reports an overall EMMA preference of 67.50%, described in the article as approximately 70%. | Maps 8–9 include the human evaluation; final says approximately 70%. | Maps 16–17 include the human evaluation and 67.50%; final omits the human evaluation. | Final does not report the human evaluation. |
| ~96.8%: the conclusion presents the segmentation and recurrent memory approach and reports competitive full-training and stronger few-shot results. | Map 9 and final cover the general approach and results, although the final overstates comparisons. | Map 18 and final cover the general approach and results, although the final overstates comparisons. | Covers the general approach and results; similar themes also appear earlier, so its output does not demonstrate access to the conclusion. |

Correction to an earlier discussion: the backpropagation example starts at roughly **70%**, not the middle third of the document. In the regenerated chunks, it occurs near the end of chunk 6 for the 1,000 setting and at the beginning of chunk 13 for the 500 setting; both Map summaries captured its direction. This is an observation of two different chunking contexts, not a controlled test of the same input position.

## 5. Faithfulness and information loss

In the 1,000-token run, Map 4 asserts that EMMA outperformed BART, LED, HEPOS, and SUMMN. The final repeats a broad superiority claim. The source's Table 2 does not support universal superiority: for example, GOVREPORT aggregate R is 46.50 for LED versus 45.77 for EMMA-LARGE. The 500-token final also makes a broad superiority claim that should be qualified. This is a faithfulness issue and potential Map-to-Reduce error propagation; it is not proof of positional bias.

The specific backpropagation result is in the relevant Map summaries but not the final summaries. Likewise, the 500-token Map 17 includes the human preference result, while its final summary omits it. Both are consistent with Reduce-stage information selection or compression. A short final summary is not expected to retain every detail; importance was judged manually and these examples were selected after seeing the outputs, not from a pre-registered balanced checklist.

The PDF-to-text conversion produces imperfect paragraph boundaries and some damaged formula/table formatting. These artifacts can affect chunk boundaries, factual interpretation, and token counts. The reference abstract emphasizes broad contributions and does not include all selected details; ROUGE alone cannot establish whether a summary faithfully preserves facts.

## 6. ROUGE results

All values are F1 against the same human-written abstract, using `rouge_score` with stemming:

| Setting | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|
| Map-Reduce, chunk 1,000 | 0.3625 | 0.0456 | 0.1618 |
| Map-Reduce, chunk 500 | 0.4304 | 0.1146 | 0.2089 |
| Baseline, first 3,500 tokens | 0.4709 | 0.1108 | 0.2141 |

The baseline scores higher on ROUGE-1 and ROUGE-L, while chunk 500 is slightly higher on ROUGE-2. An introduction and an abstract may emphasize similar contributions, providing a plausible explanation, but causation is untested. Higher lexical overlap neither proves better factuality nor establishes position bias. No statistical generalization can be drawn from one document and one run per setting.

## 7. Follow-up retrieval tests

Three small controlled retrieval tests were run after the original analysis. All used `qwen3:4b-instruct-2507-q4_K_M`, `num_ctx=4096`, temperature 0, seed 42, and an output limit of 32 tokens. Each used three synthetic project/code facts; for each fact, the same target appeared once per request at each of three positions, producing nine requests. The task was to return the requested code. Each fact and its question remained the same across positions.

| Test and change | Approximate target positions | Beginning | Middle | End |
|---|---|---:|---:|---:|
| 1. Repetitive synthetic background, one target code | 5.43%, 49.50%, 94.01% | 3/3 | 3/3 | 3/3 |
| 2. First 3,000 tokens of the project article; one inserted target code | 6.17%, 50.62%, 95.20% | 3/3 | 3/3 | 3/3 |
| 3. Same article excerpt, with one target and 12 similar distractor codes | 5.70%, 50.51%, 95.57% | 3/3 | 3/3 | 3/3 |

All three returned the expected code in every condition: no middle-position drop was observed. Each prompt contained the target once; project/code facts were synthetic, not claims by the article. Test 3 retained distractor positions and order while moving the target. Its prompt had 3,318 counted tokens, plus 32 reserved for output and a 128-token margin. Percentages are approximate positions in the text prompt; model template tokens are not measured. Test 2 accepted two correct codes surrounded by extra punctuation or text.

The tests have a ceiling result, only three similarly structured facts, one model and seed, and a fixed question at the end. The synthetic insertions are recognizable and the task measures retrieval, not summary quality. Thus these results do not prove the model has no positional bias or that chunking mitigates it. Multiple aspects changed across versions, so the comparisons do not isolate the distractors' causal effect.

Article-background artifacts: [run metadata](../results/lost_in_middle_article/run_20261216_140153_444278/metadata.json), [individual prompts and responses](../results/lost_in_middle_article/run_20261216_140153_444278/responses.jsonl), [summary](../results/lost_in_middle_article/run_20261216_140153_444278/summary.json).

Distractor-test artifacts: [run metadata](../results/lost_in_middle_distractors/run_20261216_142516_213217/metadata.json), [individual prompts and responses](../results/lost_in_middle_distractors/run_20261216_142516_213217/responses.jsonl), [summary](../results/lost_in_middle_distractors/run_20261216_142516_213217/summary.json).

## 8. Further controlled experiments

These additional experiments have **not been run**. To extend the small retrieval tests and examine summarization:

1. Prepare multiple distinct, unambiguous factual statements and comparable neutral filler. Place the same target fact near the beginning, middle, and end while keeping total prompt length, query, model, generation settings, and filler content as stable as possible. Verify actual token positions and ensure the fact occurs only once in each prompt.
2. Ask the same question or request the same factual extraction for every position. Record the full prompt, token positions, response, model tag, Ollama version, seed, and generation settings. Score exact factual correctness against a prewritten answer, including omission and contradiction.
3. Repeat across several facts and seeds, and rotate filler arrangements to reduce topic or surrounding-text effects. Compare accuracy per position, with uncertainty; one item or one run cannot establish a U-shaped pattern. A positional retrieval test is informative but is not itself a summarization experiment.
4. Separately test summarization using the same document content with controlled order or injected marked facts, the same output budget, and an independently prepared fact checklist. Track source → Map → Reduce and report whether each fact is correct, omitted, or contradicted. Reordering may change coherence, which must be acknowledged.
5. Test 500 and 1,000 chunk settings under matched prompts and evaluate many facts/documents. Record token budgets, elapsed time, and intermediate outputs. Hierarchical Reduce may be needed if combined summaries exceed context.

For the course video, separately demonstrate the same document portion with two chunk sizes and at least three chunks, and calculate ROUGE for both using a human-written reference appropriate to that portion. Whole-document ROUGE against the whole-document abstract is not automatically a valid reference for a shortened portion.

## 9. Source artifacts

- [Source text](../data/document.txt), [reference abstract](../data/reference.txt).
- [Map 1000](../results/map/chunk_1000/output_384/map_summaries_20261214_200121_158356.json), [Reduce 1000](../results/reduce/chunk_1000/reduce_summary_20261214_201400_761822.json).
- [Map 500](../results/map/chunk_500/output_384/map_summaries_20261215_182446_646438.json), [Reduce 500](../results/reduce/chunk_500/reduce_summary_20261216_122140_954235.json).
- [Baseline 3500](../results/baseline/input_3500/baseline_summary_20261214_202319_397710.json).
- [Evaluation 1000](../results/evaluation/chunk_1000_vs_baseline_3500/rouge_scores_20261215_180543_129885.json), [evaluation 500](../results/evaluation/chunk_500_vs_baseline_3500/rouge_scores_20261216_122955_946070.json).
