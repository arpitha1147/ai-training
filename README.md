# AI Training — Day 03: RAG FAQ Assistant

A Retrieval-Augmented Generation (RAG) customer support FAQ assistant built with ChromaDB and the Google Gemini API (`gemini-3.5-flash-lite`).

## Overview

- **Knowledge Base:** 10 shopping FAQs stored and queried in ChromaDB.
- **Retrieval & Generation:** Retrieves top matching FAQs and generates answers strictly from the retrieved context using `gemini-3.5-flash-lite`.
- **Hallucination Guardrail:** Declines to guess when an answer is outside the provided FAQ context.

## Notebook

- `assignment.ipynb`: Contains the ChromaDB setup, FAQ collection, RAG assistant function, and test queries for both in-scope and out-of-scope questions.

## Setup

1. Create and activate a Python virtual environment (`.venv`).
2. Install dependencies (`google-genai`, `chromadb`, and Jupyter dependencies).
3. Add your Gemini API key when running locally, and remove any exposed key before committing to GitHub.
