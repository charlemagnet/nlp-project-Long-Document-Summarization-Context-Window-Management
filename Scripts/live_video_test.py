import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import map_summaries as map_stage
import reduce_summaries as reduce_stage
from chunk_document import count_tokens, create_chunks, document
from evaluate_rouge import calculate_rouge


PROJECT_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = PROJECT_DIR / "data" / "video_document.txt"
REFERENCE_PATH = PROJECT_DIR / "data" / "reference.txt"
RESULTS_DIR = PROJECT_DIR / "results" / "video_live"
CHUNK_SIZES = (1000, 500)


def save_json(path, value):
    with path.open("x", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2, ensure_ascii=False)


def print_f1(scores):
    for metric in ("rouge1", "rouge2", "rougeL"):
        print(f"  {metric} F1: {scores[metric]['f1']:.4f}", flush=True)


def run_pipeline(video_text, reference, chunk_size, run_dir):
    started = time.perf_counter()
    chunks = create_chunks(video_text, chunk_size)
    if len(chunks) < 3:
        raise ValueError(f"Chunk size {chunk_size} produced fewer than 3 chunks.")

    print(f"\n=== CHUNK SIZE {chunk_size}: {len(chunks)} CHUNKS ===", flush=True)
    map_results = []
    map_path = run_dir / f"map_{chunk_size}.jsonl"
    with map_path.open("x", encoding="utf-8") as map_file:
        for index, chunk in enumerate(chunks, start=1):
            print(f"\nMAP {index}/{len(chunks)} ({count_tokens(chunk)} tokens)", flush=True)
            result = map_stage.summarize_chunk(chunk, index, len(chunks))
            map_results.append(result)
            map_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            map_file.flush()
            print(result["summary"], flush=True)
            print(f"Done reason: {result['done_reason']}", flush=True)
            if result["done_reason"] != "stop":
                print("Warning: inspect this Map output for truncation.", flush=True)

    prompt = reduce_stage.build_reduce_prompt(map_results)
    prompt_tokens = count_tokens(prompt)
    budget = prompt_tokens + reduce_stage.MAX_OUTPUT_TOKENS + reduce_stage.CONTEXT_MARGIN
    print(f"\nREDUCE context budget: {budget}/{map_stage.NUM_CTX}", flush=True)
    if budget > map_stage.NUM_CTX:
        raise ValueError("Reduce prompt exceeds the estimated context budget.")

    summary, reason = reduce_stage.generate_summary(
        map_stage.MODEL_NAME, map_stage.NUM_CTX,
        map_stage.TEMPERATURE, map_stage.SEED, prompt,
    )
    scores = calculate_rouge(reference, summary)
    elapsed = time.perf_counter() - started
    print(f"\nFINAL SUMMARY ({chunk_size}):\n{summary}", flush=True)
    print(f"Done reason: {reason}", flush=True)
    if reason != "stop":
        print("Warning: inspect the final summary for truncation.", flush=True)
    print("ROUGE against the authors' full-paper abstract:", flush=True)
    print_f1(scores)
    print(f"Elapsed seconds: {elapsed:.1f}", flush=True)

    result = {
        "chunk_size": chunk_size,
        "chunk_count": len(chunks),
        "map_file": map_path.name,
        "reduce_prompt_tokens": prompt_tokens,
        "final_summary": summary,
        "done_reason": reason,
        "rouge": scores,
        "elapsed_seconds": elapsed,
    }
    save_json(run_dir / f"result_{chunk_size}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    video_text = VIDEO_PATH.read_text(encoding="utf-8").strip()
    reference = REFERENCE_PATH.read_text(encoding="utf-8").strip()
    if not video_text or not reference:
        raise ValueError("Video document or reference is empty.")
    print(f"Full document tokens: {count_tokens(document)}", flush=True)
    print(f"Ollama num_ctx: {map_stage.NUM_CTX}", flush=True)
    print(f"Video excerpt tokens: {count_tokens(video_text)}", flush=True)
    print("Reference: authors' full-paper abstract (scope differs from excerpt).", flush=True)
    for size in CHUNK_SIZES:
        chunks = create_chunks(video_text, size)
        print(f"Chunk size {size}: {len(chunks)} chunks", flush=True)
        if len(chunks) < 3:
            raise ValueError(f"Chunk size {size} produced fewer than 3 chunks.")
    if args.dry_run:
        print("Dry run complete; no model calls made.", flush=True)
        return

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = RESULTS_DIR / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(run_dir / "metadata.json", {
        "model": map_stage.MODEL_NAME,
        "num_ctx": map_stage.NUM_CTX,
        "temperature": map_stage.TEMPERATURE,
        "seed": map_stage.SEED,
        "map_max_output_tokens": map_stage.MAX_OUTPUT_TOKENS,
        "reduce_max_output_tokens": reduce_stage.MAX_OUTPUT_TOKENS,
        "video_file": str(VIDEO_PATH.relative_to(PROJECT_DIR)),
        "video_sha256": hashlib.sha256(video_text.encode("utf-8")).hexdigest(),
        "reference_file": str(REFERENCE_PATH.relative_to(PROJECT_DIR)),
        "reference_sha256": hashlib.sha256(reference.encode("utf-8")).hexdigest(),
        "reference_provenance": "Authors' human-written full-paper abstract; scope differs from excerpt.",
        "chunk_sizes": list(CHUNK_SIZES),
    })
    results = [run_pipeline(video_text, reference, size, run_dir) for size in CHUNK_SIZES]
    print("\n=== ROUGE F1 COMPARISON ===", flush=True)
    for result in results:
        print(f"Chunk size {result['chunk_size']}:", flush=True)
        print_f1(result["rouge"])
    save_json(run_dir / "comparison.json", results)
    print(f"\nResults saved to: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
