import json
import re
import sys
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


script_dir = Path(__file__).resolve().parent
scripts_dir = script_dir.parent
project_dir = scripts_dir.parent

# Allow this script to import the existing project tokenizer.
sys.path.insert(0, str(scripts_dir))

from chunk_document import count_tokens


MODEL_NAME = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_URL = "http://localhost:11434/api/generate"

NUM_CTX = 4096
MAX_OUTPUT_TOKENS = 32
CONTEXT_MARGIN = 128
TEMPERATURE = 0
SEED = 42

OUTPUT_ROOT = project_dir / "results" / "lost_in_middle"

POSITIONS = {
    "beginning": 1,
    "middle": 12,
    "end": 23,
}

TEST_CASES = [
    {
        "id": "case_1",
        "fact": "The verification code for the Arven project is LQM-3816.",
        "question": "What is the verification code for the Arven project?",
        "answer": "LQM-3816",
    },
    {
        "id": "case_2",
        "fact": "The verification code for the Besra project is TFP-6042.",
        "question": "What is the verification code for the Besra project?",
        "answer": "TFP-6042",
    },
    {
        "id": "case_3",
        "fact": "The verification code for the Corim project is HVN-7295.",
        "question": "What is the verification code for the Corim project?",
        "answer": "HVN-7295",
    },
]

FILLER_PARAGRAPH = (
    "The archive contains routine notes about document organization. "
    "Several teams review these notes during their regular meetings. "
    "The notes describe schedules, general procedures, and administrative "
    "observations. Each section is stored with an internal index so that "
    "readers can find it later. The archive does not contain personal data. "
    "Its purpose is to provide background material for a reading exercise."
)


def make_filler_blocks():
    return [
        f"Archive section {index + 1}:\n{FILLER_PARAGRAPH}"
        for index in range(24)
    ]


def build_prompt(case, insert_at):
    blocks = make_filler_blocks()

    prefix = (
        "Read the archive and answer the question using only its contents.\n"
        "Return only the verification code. Do not explain your answer.\n\n"
        "Archive:\n"
    )

    before_fact = "\n\n".join(blocks[:insert_at])
    after_fact = "\n\n".join(blocks[insert_at:])

    before_target = prefix + before_fact + "\n\n"
    target = f"Verification note:\n{case['fact']}"

    prompt = (
        before_target
        + target
        + "\n\n"
        + after_fact
        + f"\n\nQuestion: {case['question']}\n"
        + "Answer:"
    )

    target_start_tokens = count_tokens(before_target)
    prompt_tokens = count_tokens(prompt)

    return prompt, target_start_tokens, prompt_tokens


def query_ollama(prompt):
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

    return result.get("response", "").strip(), result.get("done_reason")


def evaluate_answer(response, expected):
    codes = re.findall(r"\b[A-Z]{3}-\d{4}\b", response.upper())
    correct = codes == [expected]

    return {
        "detected_codes": codes,
        "correct": correct,
    }


def main():
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = OUTPUT_ROOT / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)

    results_path = run_dir / "responses.jsonl"
    summary_path = run_dir / "summary.json"

    metadata = {
        "model": MODEL_NAME,
        "num_ctx": NUM_CTX,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "context_margin": CONTEXT_MARGIN,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "positions": POSITIONS,
        "cases": TEST_CASES,
    }

    metadata_path = run_dir / "metadata.json"

    with metadata_path.open("x", encoding="utf-8") as output_file:
        json.dump(metadata, output_file, indent=2, ensure_ascii=False)

    results = []

    with results_path.open("x", encoding="utf-8") as output_file:
        for case in TEST_CASES:
            for position, insert_at in POSITIONS.items():
                prompt, target_start, prompt_tokens = build_prompt(
                    case,
                    insert_at,
                )

                estimated_total = (
                    prompt_tokens
                    + MAX_OUTPUT_TOKENS
                    + CONTEXT_MARGIN
                )

                if estimated_total > NUM_CTX:
                    raise ValueError(
                        f"Prompt exceeds context budget: "
                        f"{estimated_total}/{NUM_CTX}"
                    )

                target_percent = round(
                    100 * target_start / prompt_tokens,
                    2,
                )

                print(
                    f"\n{case['id']} | {position} | "
                    f"target position: {target_percent}%"
                )
                print(
                    f"Estimated context budget: "
                    f"{estimated_total}/{NUM_CTX}"
                )

                response, done_reason = query_ollama(prompt)
                evaluation = evaluate_answer(response, case["answer"])

                result = {
                    "case_id": case["id"],
                    "position": position,
                    "insert_at": insert_at,
                    "prompt_tokens": prompt_tokens,
                    "target_start_tokens": target_start,
                    "target_position_percent": target_percent,
                    "expected_answer": case["answer"],
                    "model_response": response,
                    "detected_codes": evaluation["detected_codes"],
                    "correct": evaluation["correct"],
                    "done_reason": done_reason,
                    "prompt": prompt,
                }

                results.append(result)

                output_file.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )
                output_file.flush()

                print(f"Expected: {case['answer']}")
                print(f"Response: {response}")
                print(f"Correct: {evaluation['correct']}")
                print(f"Done reason: {done_reason}")

    position_summary = {}

    for position in POSITIONS:
        position_results = [
            result
            for result in results
            if result["position"] == position
        ]

        correct_count = sum(
            result["correct"]
            for result in position_results
        )

        total = len(position_results)

        position_summary[position] = {
            "correct": correct_count,
            "total": total,
            "accuracy": correct_count / total if total else None,
        }

    summary = {
        "model": MODEL_NAME,
        "num_ctx": NUM_CTX,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "results_by_position": position_summary,
    }

    with summary_path.open("x", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2, ensure_ascii=False)

    print("\nResults by position:")

    for position, values in position_summary.items():
        print(
            f"{position}: "
            f"{values['correct']}/{values['total']} "
            f"({values['accuracy']:.1%})"
        )

    print(f"\nResults saved to: {run_dir}")


if __name__ == "__main__":
    main()