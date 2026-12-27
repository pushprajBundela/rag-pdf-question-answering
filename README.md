# PDF Question Answering with RAG

A small Python program that answers questions from a PDF using
Retrieval-Augmented Generation (RAG) with Google Gemini.

## How it works

1. Reads the PDF text with `pypdf`
2. Splits the text into chunks of 500 characters with 100 overlap
3. Creates an embedding for every chunk (`gemini-embedding-001`)
4. For a question, finds the top 3 chunks by cosine similarity
5. Sends only those chunks to Gemini and generates a grounded answer

If the answer is not in the PDF, it says so instead of guessing.

## Run it

```bash
pip install pypdf numpy google-genai
```

Set your Gemini API key (get one free from Google AI Studio):

```bash
# Windows PowerShell
$env:GEMINI_API_KEY = "your-key-here"

# Linux / Mac
export GEMINI_API_KEY="your-key-here"
```

Then:

```bash
python rag_pdf_qa.py college.pdf
```

Type your question, or `exit` to stop.

## Built by

Pushpraj Bundela — final-year B.Tech CSE, SVVV Indore.
Interested in Data Science, Machine Learning and Generative AI.
