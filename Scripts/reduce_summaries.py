import json
import sys
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from chunk_document import count_tokens


OLLAMA_URL = "http://localhost:11434/api/generate"

MAX_OUTPUT_TOKENS = 384
CONTEXT_MARGIN = 128

project_dir = Path(__file__).resolve().parent.parent

def load_map_results(file_path):
    with file_path.open("r", encoding="utf-8") as input_file:
        data = json.load(input_file)

    summaries = data.get("summaries", [])

    if not summaries:
        raise ValueError("The input file does not contain any map summaries.")

    for item in summaries:
        if not item.get("summary", "").strip():
            raise ValueError("The input file contains an empty map summary.")

    return data


def build_reduce_prompt(summaries):
    formatted_summaries = []

    for item in summaries:
        number = item["chunk_number"]
        summary = item["summary"].strip()
        formatted_summaries.append(f"Part {number}:\n{summary}")

    combined = "\n\n".join(formatted_summaries)

    return f"""Combine the following summaries of a scientific article into one final summary.

Preserve the article's main problem, proposed method, and key results.
Remove repetition and do not add unsupported information.
Write one coherent paragraph in English, aiming for 120 to 160 words.
Finish all sentences.

{combined}

Final summary:"""


def generate_summary(model, num_ctx, temperature, seed, prompt):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_ctx": num_ctx,
            "num_predict": MAX_OUTPUT_TOKENS,
            "temperature": temperature,
            "seed": seed,
        },
    }

    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=600) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned an error: {details}") from error
    except URLError as error:
        raise RuntimeError(
            "Could not connect to Ollama. Check that Ollama is running."
        ) from error

    summary = result.get("response", "").strip()

    if not summary:
        raise ValueError("Ollama returned an empty final summary.")

    return summary, result.get("done_reason")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python reduce_summaries.py <map_results_file>"
        )

    input_path = Path(sys.argv[1]).resolve()
    data = load_map_results(input_path)

    model = data["model"]
    num_ctx = data["num_ctx"]
    temperature = data["temperature"]
    seed = data["seed"]

    prompt = build_reduce_prompt(data["summaries"])
    prompt_tokens = count_tokens(prompt)

    estimated_total = prompt_tokens + MAX_OUTPUT_TOKENS + CONTEXT_MARGIN

    print(f"Input file: {input_path}")
    print(f"Number of map summaries: {len(data['summaries'])}")
    print(f"Reduce prompt tokens: {prompt_tokens}")
    print(f"Estimated context budget: {estimated_total}/{num_ctx}")

    if estimated_total > num_ctx:
        raise ValueError(
            "The reduce prompt exceeds the available context budget."
        )

    print("\nGenerating final summary...")

    summary, done_reason = generate_summary(
        model,
        num_ctx,
        temperature,
        seed,
        prompt,
    )

    print(f"\nDone reason: {done_reason}")
    print(f"Final summary tokens: {count_tokens(summary)}")
    print(f"\nFinal summary:\n{summary}")

    output = {
        "source_map_file": input_path.name,
        "model": model,
        "num_ctx": num_ctx,
        "map_chunk_size": data["chunk_size"],
        "reduce_max_output_tokens": MAX_OUTPUT_TOKENS,
        "temperature": temperature,
        "seed": seed,
        "reduce_prompt_tokens": prompt_tokens,
        "final_summary_tokens": count_tokens(summary),
        "done_reason": done_reason,
        "final_summary": summary,
    }

    output_dir = project_dir / "results" / "reduce" / f"chunk_{data['chunk_size']}"
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_dir / f"reduce_summary_{run_id}.json"

    with output_path.open("x", encoding="utf-8") as output_file:
        json.dump(output, output_file, indent=2, ensure_ascii=False)

    print(f"\nReduce result saved to: {output_path}")


if __name__ == "__main__":
    main()