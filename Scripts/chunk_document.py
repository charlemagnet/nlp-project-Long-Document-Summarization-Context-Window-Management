from pathlib import Path
import re

from transformers import AutoTokenizer


TOKENIZER_NAME = "Qwen/Qwen3-4B-Instruct-2507"
CHUNK_SIZE = 1000

project_dir = Path(__file__).resolve().parent.parent
document_path = project_dir / "data" / "document.txt"

document = document_path.read_text(encoding="utf-8").strip()

if not document:
    raise ValueError("document.txt is empty.")

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)


def count_tokens(text):
    return len(tokenizer.encode(text, add_special_tokens=False))


def split_long_paragraph(paragraph, max_tokens):
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces = []
    current_piece = ""

    for sentence in sentences:
        candidate = f"{current_piece} {sentence}".strip()

        if count_tokens(candidate) <= max_tokens:
            current_piece = candidate
            continue

        if current_piece:
            pieces.append(current_piece)
            current_piece = ""

        # Split an unusually long sentence by tokens as a fallback.
        if count_tokens(sentence) > max_tokens:
            token_ids = tokenizer.encode(sentence, add_special_tokens=False)

            for start in range(0, len(token_ids), max_tokens):
                piece_ids = token_ids[start : start + max_tokens]
                piece = tokenizer.decode(piece_ids, skip_special_tokens=False)
                pieces.append(piece)
        else:
            current_piece = sentence

    if current_piece:
        pieces.append(current_piece)

    return pieces


def create_chunks(text, max_tokens):
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    units = []

    for paragraph in paragraphs:
        if count_tokens(paragraph) <= max_tokens:
            units.append(paragraph)
        else:
            units.extend(split_long_paragraph(paragraph, max_tokens))

    chunks = []
    current_chunk = ""

    for unit in units:
        candidate = f"{current_chunk}\n\n{unit}".strip()

        if count_tokens(candidate) <= max_tokens:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = unit

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


if __name__ == "__main__":
    chunks = create_chunks(document, CHUNK_SIZE)

    print(f"Document tokens: {count_tokens(document)}")
    print(f"Maximum chunk size: {CHUNK_SIZE}")
    print(f"Number of chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks, start=1):
        print(f"Chunk {index}: {count_tokens(chunk)} tokens")