from pathlib import Path

from chunk_document import count_tokens, create_chunks, document


project_dir = Path(__file__).resolve().parent.parent
output_path = project_dir / "data" / "video_document.txt"

original_chunks = create_chunks(document, 1000)

if len(original_chunks) < 3:
    raise ValueError("The document contains fewer than three chunks.")

video_document = "\n\n".join(original_chunks[:3])

video_chunks_1000 = create_chunks(video_document, 1000)
video_chunks_500 = create_chunks(video_document, 500)

with output_path.open("x", encoding="utf-8") as output_file:
    output_file.write(video_document + "\n")

print(f"Full document tokens: {count_tokens(document)}")
print(f"Video document tokens: {count_tokens(video_document)}")
print(f"Chunks at size 1000: {len(video_chunks_1000)}")
print(f"Chunks at size 500: {len(video_chunks_500)}")
print(f"Video document saved to: {output_path}")