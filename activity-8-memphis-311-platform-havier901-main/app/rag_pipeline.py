"""
RAG pipeline for Memphis 311 citizen question intake.
Reuses patterns from Activity 7 (Neighborhood Knowledge Base).

Processes citizen questions through:
  1. Knowledge base search (Azure AI Search)
  2. Grounded answer generation with citations
"""
import os

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Lazy client initialization
# ---------------------------------------------------------------------------
_search_client = None
_openai_client = None


def _get_search_client():
    """Lazily initialize the Azure AI Search client."""
    global _search_client
    if _search_client is None:
        from azure.search.documents import SearchClient
        from azure.core.credentials import AzureKeyCredential
        _search_client = SearchClient(
            endpoint=os.environ["AZURE_AI_SEARCH_ENDPOINT"],
            index_name=os.environ.get(
                "AZURE_AI_SEARCH_INDEX", "memphis-311-kb"
            ),
            credential=AzureKeyCredential(
                os.environ["AZURE_AI_SEARCH_KEY"]
            ),
        )
    return _search_client


def _get_openai_client():
    """Lazily initialize the Azure OpenAI client."""
    global _openai_client
    if _openai_client is None:
        from openai import AzureOpenAI
        _openai_client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version="2024-10-21",
        )
    return _openai_client


# ---------------------------------------------------------------------------
# Step 3.1 - Knowledge Base Search
# ---------------------------------------------------------------------------
def search_knowledge_base(query: str, top_k: int = 5) -> list:
    """Search the Memphis 311 knowledge base for relevant documents.

    Uses Azure AI Search to find documents matching the citizen's
    question. Returns the top_k most relevant results.

    Args:
        query: The citizen's question or search query.
        top_k: Number of results to return (default: 5).

    Returns:
        list of dicts, each with keys:
          - content (str): Document text
          - title (str): Document title
          - score (float): Relevance score
    """
    client = _get_search_client()
    search_results = client.search(search_text=query, top=top_k)
    
    results = []
    for result in search_results:
        results.append({
            "content": result.get("content", ""),
            "title": result.get("title", "Unknown"),
            "score": result.get("@search.score", 0.0),
        })
    
    return results


# ---------------------------------------------------------------------------
# Step 3.2 - Grounded Answer Generation
# ---------------------------------------------------------------------------
def generate_grounded_answer(question: str, context: list) -> dict:
    """Generate an answer grounded in retrieved documents.

    Builds a prompt with the retrieved document context and asks
    GPT-4o to answer the question using ONLY information from
    the provided sources. Includes source citations.

    Args:
        question: The citizen's original question.
        context: List of search result dicts from search_knowledge_base.

    Returns:
        dict with keys:
          - answer (str): The generated answer
          - sources (list): List of source titles cited
          - confidence (float): Answer confidence (0.0-1.0)
          - grounded (bool): True if answer is based on retrieved docs
    """
    import json
    import re
    
    client = _get_openai_client()
    
    # Build context prompt from search results
    context_text = "\n\n".join([
        f"Source: {result['title']} (relevance: {result['score']:.2f})\nContent: {result['content']}"
        for result in context
    ])
    
    if not context:
        context_text = "No relevant documents found in the knowledge base."
    
    system_prompt = (
        "You are a helpful Memphis 311 services assistant. Answer citizen questions "
        "based ONLY on the provided source documents. If the answer cannot be found in "
        "the sources, say 'I don't have information about that in the knowledge base.' "
        "Always cite the sources you use."
    )
    
    user_prompt = (
        f"Based on these knowledge base sources:\n\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Provide an answer and list the titles of sources you referenced. "
        "Respond in JSON format with keys: answer (str), sources (list of titles), "
        "confidence (float 0.0-1.0), grounded (bool - true if answered from sources)."
    )
    
    response = client.chat.completions.create(
        model=os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=500,
    )
    
    result_text = response.choices[0].message.content
    try:
        # Try direct JSON parsing first
        result = json.loads(result_text)
    except json.JSONDecodeError:
        # Try to extract JSON from markdown code blocks
        match = re.search(r"```(?:json)?\s*([^`]+)```", result_text)
        if match:
            try:
                result = json.loads(match.group(1))
            except json.JSONDecodeError:
                result = {
                    "answer": result_text,
                    "sources": [r["title"] for r in context][:3],
                    "confidence": 0.6,
                    "grounded": bool(context),
                }
        else:
            result = {
                "answer": result_text,
                "sources": [r["title"] for r in context][:3],
                "confidence": 0.6,
                "grounded": bool(context),
            }
    
    return result


# ---------------------------------------------------------------------------
# Step 3.3 - Full question processing pipeline
# ---------------------------------------------------------------------------
def process_question(question: str) -> dict:
    """Run the full RAG pipeline on a citizen question.

    Pipeline:
      1. Search the knowledge base for relevant documents
      2. Generate a grounded answer with citations

    Args:
        question: The citizen's question about Memphis services.

    Returns:
        dict with keys:
          - answer (str)
          - sources (list)
          - confidence (float)
          - grounded (bool)
          - search_results_count (int)
    """
    # Step 1: Search the knowledge base
    search_results = search_knowledge_base(question, top_k=5)
    
    # Step 2: Generate a grounded answer
    answer_result = generate_grounded_answer(question, search_results)
    
    # Combine results
    return {
        "answer": answer_result.get("answer", ""),
        "sources": answer_result.get("sources", []),
        "confidence": answer_result.get("confidence", 0.5),
        "grounded": answer_result.get("grounded", False),
        "search_results_count": len(search_results),
    }
