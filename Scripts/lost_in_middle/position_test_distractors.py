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

from position_test_article import prepare_article_excerpt
from chunk_document import document, tokenizer


POSITIONS = {
    "beginning": 150,
    "middle": 1500,
    "end": 2850,
}

TARGET_CASES = [
    {
        "id": "case_1",
        "project": "Arven",
        "code": "LQM-3816",
    },
    {
        "id": "case_2",
        "project": "Besra",
        "code": "TFP-6042",
    },
    {
        "id": "case_3",
        "project": "Corim",
        "code": "HVN-7295",
    },
]

DISTRACTORS = [
    {"project": "Neral", "code": "LQM-3814", "position": 250},
    {"project": "Pelor", "code": "LQM-3815", "position": 450},
    {"project": "Savin", "code": "LQM-3817", "position": 650},
    {"project": "Teran", "code": "LQM-3818", "position": 850},
    {"project": "Valen", "code": "TFP-6040", "position": 1050},
    {"project": "Wesil", "code": "TFP-6041", "position": 1250},
    {"project": "Xeran", "code": "TFP-6043", "position": 1650},
    {"project": "Yorin", "code": "TFP-6044", "position": 1850},
    {"project": "Zemar", "code": "HVN-7293", "position": 2050},
    {"project": "Borel", "code": "HVN-7294", "position": 2250},
    {"project": "Deren", "code": "HVN-7296", "position": 2450},
    {"project": "Falin", "code": "HVN-7297", "position": 2650},
]

script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent.parent
output_root = project_dir / "results" / "lost_in_middle_distractors"


def make_fact(project, code):
    return (
        f"The {project} project uses the internal code {code} "
        "for its document review process."
    )


def find_insert_position(excerpt, offsets, token_position):
    if token_position >= len(offsets):
        raise ValueError(
            f"Token position {token_position} exceeds the article excerpt."
        )

    character_position = offsets[token_position][0]

    paragraph_boundary = excerpt.find(
        "\n\n",
        character_position,
    )

    if paragraph_boundary == -1:
        raise ValueError(
            "No paragraph boundary was found after "
            f"token position {token_position}."
        )

    return paragraph_boundary


def build_prompt(excerpt, target, target_position):
    encoded = tokenizer(
        excerpt,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    offsets = encoded["offset_mapping"]

    insertions = []

    for distractor in DISTRACTORS:
        character_position = find_insert_position(
            excerpt,
            offsets,
            distractor["position"],
        )

        insertions.append(
            {
                "character_position": character_position,
                "requested_token_position": distractor["position"],
                "kind": "distractor",
                "text": make_fact(
                    distractor["project"],
                    distractor["code"],
                ),
            }
        )

    target_character_position = find_insert_position(
        excerpt,
        offsets,
        target_position,
    )

    insertions.append(
        {
            "character_position": target_character_position,
            "requested_token_position": target_position,
            "kind": "target",
            "text": make_fact(
                target["project"],
                target["code"],
            ),
        }
    )

    insertions.sort(
        key=lambda item: (
            item["character_position"],
            item["requested_token_position"],
        )
    )

    instruction = (
        "Read the following text and answer the question using its contents.\n"
        "Return only the requested code. Do not explain your answer.\n\n"
        "Text:\n"
    )

    prompt_parts = [instruction]
    previous_character_position = 0
    target_prefix = None

    for insertion in insertions:
        character_position = insertion["character_position"]

        prompt_parts.append(
            excerpt[previous_character_position:character_position]
        )
        prompt_parts.append("\n\n")

        if insertion["kind"] == "target":
            target_prefix = "".join(prompt_parts)

        prompt_parts.append(insertion["text"])

        previous_character_position = character_position

    prompt_parts.append(excerpt[previous_character_position:])

    prompt_parts.append(
        f"\n\nQuestion: What is the internal code for "
        f"the {target['project']} project?\n"
        "Answer:"
    )

    prompt = "".join(prompt_parts)

    if target_prefix is None:
        raise ValueError("The target fact was not inserted.")

    if prompt.count(target["code"]) != 1:
        raise ValueError(
            "The target code must occur exactly once in the prompt."
        )

    target_start_tokens = count_tokens(target_prefix)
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
        "article_excerpt_tokens": excerpt_tokens,
        "target_positions": POSITIONS,
        "target_cases": TARGET_CASES,
        "distractors": DISTRACTORS,
        "note": (
            "All project names and codes are synthetic test insertions. "
            "They are not claims from the source article."
        ),
    }

    with (run_dir / "metadata.json").open(
        "x",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            metadata,
            output_file,
            indent=2,
            ensure_ascii=False,
        )

    results = []
    results_path = run_dir / "responses.jsonl"

    with results_path.open("x", encoding="utf-8") as output_file:
        for target in TARGET_CASES:
            for position_name, token_position in POSITIONS.items():
                prompt, target_start, prompt_tokens = build_prompt(
                    excerpt,
                    target,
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
                    f"\n{target['id']} | {position_name} | "
                    f"target position: {target_percent}%"
                )
                print(
                    f"Estimated context budget: "
                    f"{estimated_total}/{NUM_CTX}"
                )

                response, done_reason = query_ollama(prompt)
                evaluation = evaluate_answer(
                    response,
                    target["code"],
                )

                result = {
                    "case_id": target["id"],
                    "position": position_name,
                    "requested_source_token_position": token_position,
                    "target_start_tokens": target_start,
                    "target_position_percent": target_percent,
                    "prompt_tokens": prompt_tokens,
                    "expected_answer": target["code"],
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

                print(f"Expected: {target['code']}")
                print(f"Response: {response}")
                print(f"Correct: {evaluation['correct']}")
                print(f"Done reason: {done_reason}")

    position_summary = {}

    for position_name in POSITIONS:
        position_results = [
            result
            for result in results
            if result["position"] == position_name
        ]

        correct_count = sum(
            result["correct"]
            for result in position_results
        )

        total = len(position_results)

        position_summary[position_name] = {
            "correct": correct_count,
            "total": total,
            "accuracy": correct_count / total if total else None,
        }

    summary = {
        "model": MODEL_NAME,
        "source_file": "data/document.txt",
        "source_sha256": document_hash,
        "article_excerpt_tokens": excerpt_tokens,
        "distractor_count": len(DISTRACTORS),
        "results_by_position": position_summary,
    }

    with (run_dir / "summary.json").open(
        "x",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            summary,
            output_file,
            indent=2,
            ensure_ascii=False,
        )

    print("\nResults by position:")

    for position_name, values in position_summary.items():
        print(
            f"{position_name}: "
            f"{values['correct']}/{values['total']} "
            f"({values['accuracy']:.1%})"
        )

    print(f"\nResults saved to: {run_dir}")


if __name__ == "__main__":
    main()