import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from datetime import datetime

from chunk_document import create_chunks, count_tokens, document


MODEL_NAME = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_URL = "http://localhost:11434/api/generate"

NUM_CTX = 4096
CHUNK_SIZE = 500
MAX_OUTPUT_TOKENS = 384
TEMPERATURE = 0
SEED = 42

project_dir = Path(__file__).resolve().parent.parent
output_dir = (
    project_dir
    / "results"
    / "map"
    / f"chunk_{CHUNK_SIZE}"
    / f"output_{MAX_OUTPUT_TOKENS}"
)
run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
output_path = output_dir / f"map_summaries_{run_id}.json"


def summarize_chunk(chunk, index, total):
    prompt = f"""Summarize the following excerpt from a scientific article.

Preserve the main ideas, methods, and results stated in this excerpt.
Do not add information or reverse the meaning of the source.
Write one concise paragraph in English, aiming for 100 to 150 words.
Finish all sentences.

Excerpt {index} of {total}:
{chunk}

Summary:"""

    prompt_tokens = count_tokens(prompt)

    # Reserve additional space for model-specific formatting.
    if prompt_tokens + MAX_OUTPUT_TOKENS + 128 > NUM_CTX:
        raise ValueError(
            f"Chunk {index} exceeds the available context budget."
        )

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
        raise ValueError(f"Ollama returned an empty summary for chunk {index}.")

    return {
        "chunk_number": index,
        "chunk_tokens": count_tokens(chunk),
        "prompt_tokens": prompt_tokens,
        "summary_tokens": count_tokens(summary),
        "summary": summary,
        "done_reason": result.get("done_reason"),
    }


def main():
    chunks = create_chunks(document, CHUNK_SIZE)
    summaries = []

    print(f"Model: {MODEL_NAME}")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Context length: {NUM_CTX}")

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nProcessing chunk {index}/{len(chunks)}...")

        result = summarize_chunk(chunk, index, len(chunks))
        summaries.append(result)

        print(f"Chunk tokens: {result['chunk_tokens']}")
        print(f"Summary tokens: {result['summary_tokens']}")
        print(f"Done reason: {result['done_reason']}")
        print(f"Summary:\n{result['summary']}")

    output_dir.mkdir(parents=True, exist_ok=True)
    
    output = {
        "model": MODEL_NAME,
        "num_ctx": NUM_CTX,
        "chunk_size": CHUNK_SIZE,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "summaries": summaries,
    }

    with output_path.open("x", encoding="utf-8") as output_file:
        json.dump(output, output_file, indent=2, ensure_ascii=False)

    print(f"\nMap summaries saved to: {output_path}")


if __name__ == "__main__":
    main()