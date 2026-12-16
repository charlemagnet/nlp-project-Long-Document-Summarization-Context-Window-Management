import json
import sys
from datetime import datetime
from pathlib import Path

from rouge_score import rouge_scorer


project_dir = Path(__file__).resolve().parent.parent
reference_path = project_dir / "data" / "reference.txt"


def load_json(file_path):
    with file_path.open("r", encoding="utf-8") as input_file:
        return json.load(input_file)


def calculate_rouge(reference, summary):
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,
    )

    scores = scorer.score(reference, summary)

    return {
        metric: {
            "precision": score.precision,
            "recall": score.recall,
            "f1": score.fmeasure,
        }
        for metric, score in scores.items()
    }


def print_scores(label, scores):
    print(f"\n{label}")

    for metric, values in scores.items():
        print(
            f"{metric}: "
            f"precision={values['precision']:.4f}, "
            f"recall={values['recall']:.4f}, "
            f"f1={values['f1']:.4f}"
        )


def main():
    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage: python evaluate_rouge.py "
            "<reduce_results_file> <baseline_results_file>"
        )

    reduce_path = Path(sys.argv[1]).resolve()
    baseline_path = Path(sys.argv[2]).resolve()

    reference = reference_path.read_text(encoding="utf-8").strip()

    if not reference:
        raise ValueError("reference.txt is empty.")

    reduce_data = load_json(reduce_path)
    baseline_data = load_json(baseline_path)

    map_reduce_summary = reduce_data["final_summary"].strip()
    baseline_summary = baseline_data["baseline_summary"].strip()

    if not map_reduce_summary or not baseline_summary:
        raise ValueError("One of the generated summaries is empty.")

    map_reduce_scores = calculate_rouge(reference, map_reduce_summary)
    baseline_scores = calculate_rouge(reference, baseline_summary)

    print(f"Reference file: {reference_path}")
    print(f"Map-Reduce file: {reduce_path.name}")
    print(f"Baseline file: {baseline_path.name}")

    print_scores("Map-Reduce ROUGE scores", map_reduce_scores)
    print_scores("Baseline ROUGE scores", baseline_scores)

    output = {
        "reference_file": str(reference_path.relative_to(project_dir)),
        "map_reduce_file": reduce_path.name,
        "baseline_file": baseline_path.name,
        "use_stemmer": True,
        "map_reduce_scores": map_reduce_scores,
        "baseline_scores": baseline_scores,
    }

    chunk_size = reduce_data["map_chunk_size"]
    baseline_input = baseline_data["max_input_tokens"]

    output_dir = (
        project_dir
        / "results"
        / "evaluation"
        / f"chunk_{chunk_size}_vs_baseline_{baseline_input}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_dir / f"rouge_scores_{run_id}.json"

    with output_path.open("x", encoding="utf-8") as output_file:
        json.dump(output, output_file, indent=2, ensure_ascii=False)

    print(f"\nROUGE results saved to: {output_path}")


if __name__ == "__main__":
    main()