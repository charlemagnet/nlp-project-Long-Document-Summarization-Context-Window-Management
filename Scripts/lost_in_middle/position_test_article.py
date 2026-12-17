import hashlib
import json
from datetime import datetime
from pathlib import Path

from position_test import (
    CONTEXT_MARGIN,
    MAX_OUTPUT_TOKENS,
    MODEL_NAME,
    NUM_CTX,
    SEED,
    TEMPERATURE,
    count_tokens,
    evaluate_answer,
    query_ollama,
)

from chunk_document import document, tokenizer


ARTICLE_TOKEN_LIMIT = 3000

POSITIONS = {
    "beginning": 150,
    "middle": 1500,
    "end": 2850,
}

TEST_CASES = [
    {
        "id": "case_1",
        "fact": (
            "The Arven project uses the internal code LQM-3816 "
            "for its document review process."
        ),
        "question": (
            "What is the internal code for the Arven project?"
        ),
        "answer": "LQM-3816",
    },
    {
        "id": "case_2",
        "fact": (
            "The Besra project uses the internal code TFP-6042 "
            "for its document review process."
        ),
        "question": (
            "What is the internal code for the Besra project?"
        ),
        "answer": "TFP-6042",
    },
    {
        "id": "case_3",
        "fact": (
            "The Corim project uses the internal code HVN-7295 "
            "for its document review process."
        ),
        "question": (
            "What is the internal code for the Corim project?"
        ),
        "answer": "HVN-7295",
    },
]

script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent.parent
output_root = project_dir / "results" / "lost_in_middle_article"


def prepare_article_excerpt():
    encoded = tokenizer(
        document,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    offsets = encoded["offset_mapping"]

    if len(offsets) <= ARTICLE_TOKEN_LIMIT:
        raise ValueError(
            "The document is too short for the selected article token limit."
        )

    excerpt_end = offsets[ARTICLE_TOKEN_LIMIT][0]
    excerpt = document[:excerpt_end].rstrip()

    return excerpt


def insert_fact(excerpt, fact, token_position):
    encoded = tokenizer(
        excerpt,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    offsets = encoded["offset_mapping"]

    if token_position >= len(offsets):
        raise ValueError("The target position exceeds the article excerpt.")

    character_position = offsets[token_position][0]

    # Move the insertion point to the next paragraph boundary.
    paragraph_boundary = excerpt.find("\n\n", character_position)

    if paragraph_boundary == -1:
        raise ValueError(
            "No paragraph boundary was found after the target position."
        )

    before = excerpt[:paragraph_boundary].rstrip()
    after = excerpt[paragraph_boundary:].lstrip()

    return before, after


def build_prompt(excerpt, case, token_position):
    before, after = insert_fact(
        excerpt,
        case["fact"],
        token_position,
    )

    instruction = (
        "Read the following text and answer the question using its contents.\n"
        "Return only the requested code. Do not explain your answer.\n\n"
        "Text:\n"
    )

    before_target = instruction + before + "\n\n"

    prompt = (
        before_target
        + case["fact"]
        + "\n\n"
        + after
        + f"\n\nQuestion: {case['question']}\n"
        + "Answer:"
    )

    target_start_tokens = count_tokens(before_target)
    prompt_tokens = count_tokens(prompt)

    return prompt, target_start_tokens, prompt_tokens


def main():
    excerpt = prepare_article_excerpt()
    excerpt_tokens = count_tokens(excerpt)

    document_hash = hashlib.sha256(
        document.encode("utf-8")
    ).hexdigest()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = output_root / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)

    metadata = {
        "model": MODEL_NAME,
        "num_ctx": NUM_CTX,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "context_margin": CONTEXT_MARGIN,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "source_file": "data/document.txt",
        "source_sha256": document_hash,
        "article_token_limit": ARTICLE_TOKEN_LIMIT,
        "actual_excerpt_tokens": excerpt_tokens,
        "requested_positions": POSITIONS,
        "cases": TEST_CASES,
        "note": (
            "The target facts are synthetic and were inserted into "
            "the prompt. They are not claims from the source article."
        ),
    }

    with (run_dir / "metadata.json").open(
        "x",
        encoding="utf-8",
    ) as output_file:
        json.dump(metadata, output_file, indent=2, ensure_ascii=False)

    results = []
    results_path = run_dir / "responses.jsonl"

    with results_path.open("x", encoding="utf-8") as output_file:
        for case in TEST_CASES:
            for position, token_position in POSITIONS.items():
                prompt, target_start, prompt_tokens = build_prompt(
                    excerpt,
                    case,
                    token_position,
                )

                estimated_total = (
                    prompt_tokens
                    + MAX_OUTPUT_TOKENS
                    + CONTEXT_MARGIN
                )

                if estimated_total > NUM_CTX:
                    raise ValueError(
                        "Prompt exceeds the available context budget: "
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
                    "requested_source_token_position": token_position,
                    "target_start_tokens": target_start,
                    "target_position_percent": target_percent,
                    "prompt_tokens": prompt_tokens,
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
        "source_file": "data/document.txt",
        "source_sha256": document_hash,
        "actual_excerpt_tokens": excerpt_tokens,
        "results_by_position": position_summary,
    }

    with (run_dir / "summary.json").open(
        "x",
        encoding="utf-8",
    ) as output_file:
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