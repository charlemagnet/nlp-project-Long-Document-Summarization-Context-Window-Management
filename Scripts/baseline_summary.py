import json
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from chunk_document import count_tokens, document, tokenizer


MODEL_NAME = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_URL = "http://localhost:11434/api/generate"

NUM_CTX = 4096
MAX_INPUT_TOKENS = 3500
MAX_OUTPUT_TOKENS = 384
CONTEXT_MARGIN = 128
TEMPERATURE = 0
SEED = 42

project_dir = Path(__file__).resolve().parent.parent
output_dir = project_dir / "results" / "baseline" / f"input_{MAX_INPUT_TOKENS}"

def truncate_document(text, max_tokens):
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    truncated_ids = token_ids[:max_tokens]

    return tokenizer.decode(
        truncated_ids,
        skip_special_tokens=False,
    )


def build_baseline_prompt(text):
    return f"""Summarize the following beginning of a scientific article.

Preserve the main problem, proposed method, and key results stated in the text.
Do not add unsupported information.
Write one coherent paragraph in English, aiming for 120 to 160 words.
Finish all sentences.

Article excerpt:
{text}

Summary:"""


def generate_summary(prompt):
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_ctx": NUM_CTX,
            "num_predict": MAX_OUTPUT_TOKENS,
            "temperature": TEMPERATURE,
            "seed": SEED,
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
        raise ValueError("Ollama returned an empty baseline summary.")

    return summary, result.get("done_reason")


def main():
    truncated_text = truncate_document(document, MAX_INPUT_TOKENS)
    prompt = build_baseline_prompt(truncated_text)

    input_tokens = count_tokens(truncated_text)
    prompt_tokens = count_tokens(prompt)

    estimated_total = prompt_tokens + MAX_OUTPUT_TOKENS + CONTEXT_MARGIN

    print(f"Full document tokens: {count_tokens(document)}")
    print(f"Baseline input tokens: {input_tokens}")
    print(f"Baseline prompt tokens: {prompt_tokens}")
    print(f"Estimated context budget: {estimated_total}/{NUM_CTX}")

    if estimated_total > NUM_CTX:
        raise ValueError(
            "The baseline prompt exceeds the available context budget."
        )

    print("\nGenerating baseline summary...")

    summary, done_reason = generate_summary(prompt)

    print(f"\nDone reason: {done_reason}")
    print(f"Baseline summary tokens: {count_tokens(summary)}")
    print(f"\nBaseline summary:\n{summary}")

    output = {
        "model": MODEL_NAME,
        "num_ctx": NUM_CTX,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "actual_input_tokens": input_tokens,
        "prompt_tokens": prompt_tokens,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "done_reason": done_reason,
        "summary_tokens": count_tokens(summary),
        "baseline_summary": summary,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_dir / f"baseline_summary_{run_id}.json"

    with output_path.open("x", encoding="utf-8") as output_file:
        json.dump(output, output_file, indent=2, ensure_ascii=False)

    print(f"\nBaseline result saved to: {output_path}")


if __name__ == "__main__":
    main()