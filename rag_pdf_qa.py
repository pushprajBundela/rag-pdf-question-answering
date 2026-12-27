"""
Ask questions from a PDF using RAG (Retrieval-Augmented Generation).

How it works:
1. Read the PDF text
2. Split the text into small chunks
3. Create an embedding for every chunk
4. For a question, find the 3 most similar chunks
5. Send those chunks to Gemini and generate the answer

Before running:
    pip install pypdf numpy google-genai
    Set GEMINI_API_KEY in your environment
"""

import os
import sys

import numpy as np
from google import genai
from pypdf import PdfReader

# Model names kept in one place so they are easy to change
EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"

CHUNK_SIZE = 500   # characters in one chunk
OVERLAP = 100      # how much the next chunk overlaps the previous one
TOP_K = 3          # how many chunks to send for the answer


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY is not set. Set it first, then run again.")
    return genai.Client(api_key=api_key)


def read_pdf(path):
    """Join the text of all pages into one string."""
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:  # some pages have no text, only images
            pages.append(text)
    return "\n".join(pages)


def make_chunks(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """Cut the text into overlapping chunks.

    The overlap makes sure a line cut at the edge of one chunk
    appears again in the next chunk, so context is not lost.
    """
    chunks = []
    step = size - overlap
    for start in range(0, len(text), step):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def embed(client, text):
    """Create the embedding vector for one piece of text."""
    result = client.models.embed_content(model=EMBED_MODEL, contents=text)
    return np.array(result.embeddings[0].values)


def cosine(a, b):
    """Similarity between two vectors, between -1 and 1."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def find_relevant(client, question, chunks, vectors):
    """Return the TOP_K chunks most similar to the question."""
    q_vector = embed(client, question)
    scored = [(cosine(q_vector, v), chunk) for v, chunk in zip(vectors, chunks)]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [chunk for score, chunk in scored[:TOP_K]]


def answer_question(client, question, context):
    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say: Information not found in the PDF.

Context:
{context}

Question: {question}
Answer:"""
    response = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
    return response.text


def main():
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "college.pdf"
    client = get_client()

    print(f"Reading PDF: {pdf_path}")
    text = read_pdf(pdf_path)
    if not text.strip():
        sys.exit("No text found in the PDF. It may be a scanned PDF.")

    chunks = make_chunks(text)
    print(f"Created {len(chunks)} chunks. Generating embeddings...")
    vectors = [embed(client, chunk) for chunk in chunks]
    print("Ready. Ask your question, or type 'exit' to stop.")

    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in ("exit", "quit", ""):
            break
        relevant = find_relevant(client, question, chunks, vectors)
        context = "\n\n".join(relevant)
        print("\nAnswer:", answer_question(client, question, context))


if __name__ == "__main__":
    main()
