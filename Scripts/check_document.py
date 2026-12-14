from pathlib import Path

from transformers import AutoTokenizer

# Qwen3 4B Instruct official tokenizer source
TOKENIZER_NAME = "Qwen/Qwen3-4B-Instruct-2507"

# firt context length
NUM_CTX = 4096

project_dir = Path(__file__).resolve().parent.parent

document_path = project_dir / "data" / "document.txt"
reference_path = project_dir / "data" / "reference.txt"

# Keep the format
document = document_path.read_text(encoding="utf-8").strip()
reference = reference_path.read_text(encoding="utf-8").strip()

if not document:
    raise ValueError("document.txt is empty.")

if not reference:
    raise ValueError("reference.txt is empty")

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

# Only data's token counts
document_tokens = len(tokenizer.encode(document, add_special_tokens=False))
reference_tokens = len(tokenizer.encode(reference, add_special_tokens=False))

print(f"Document char number: {len(document)}")
print(f"Document Token number: {document_tokens}")
print(f"Reference token number: {reference_tokens}")
print(f"Expected num_ctx: {NUM_CTX}")
print(f"Document / num_ctx ratio: {document_tokens / NUM_CTX:.2f}")

if document_tokens > NUM_CTX:
    print("Conculision: The document is longer than context.")
else:
    print("Conculision: The document is shorter than context.")