"""
NLP pipeline for Memphis 311 text complaint intake.
Reuses patterns from Activity 5 (Constituent Services Hub).

Processes text complaints through:
  1. PII redaction (must happen FIRST)
  2. Sentiment analysis
  3. Intent classification
  4. Key phrase extraction
"""
import os

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Lazy client initialization
# ---------------------------------------------------------------------------
_language_client = None
_openai_client = None


def _get_language_client():
    """Lazily initialize the Azure AI Language client."""
    global _language_client
    if _language_client is None:
        from azure.ai.textanalytics import TextAnalyticsClient
        from azure.core.credentials import AzureKeyCredential
        _language_client = TextAnalyticsClient(
            endpoint=os.environ["AZURE_AI_LANGUAGE_ENDPOINT"],
            credential=AzureKeyCredential(
                os.environ["AZURE_AI_LANGUAGE_KEY"]
            ),
        )
    return _language_client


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
# Step 1.1 - PII Redaction
# ---------------------------------------------------------------------------
def redact_pii(text: str) -> dict:
    """Detect and redact PII from complaint text.

    Uses Azure AI Language PII detection to find personal information
    (names, SSNs, addresses, phone numbers) and replace them with
    category labels like [PERSON], [SSN], [ADDRESS].

    Args:
        text: Raw complaint text that may contain PII.

    Returns:
        dict with keys:
          - redacted_text (str): Text with PII replaced by labels
          - entities_found (list): List of entity category strings
          - entity_count (int): Number of PII entities detected
    """
    client = _get_language_client()
    result = client.recognize_pii_entities([text])[0]
    
    redacted_text = result.redacted_text
    entities_found = list(set(entity.category for entity in result.entities))
    entity_count = len(result.entities)
    
    return {
        "redacted_text": redacted_text,
        "entities_found": entities_found,
        "entity_count": entity_count,
    }


# ---------------------------------------------------------------------------
# Step 1.2 - Sentiment Analysis
# ---------------------------------------------------------------------------
def analyze_sentiment(text: str) -> dict:
    """Analyze sentiment of complaint text.

    Uses Azure AI Language to determine overall sentiment
    (positive, neutral, negative, mixed) with confidence scores.

    Args:
        text: Complaint text (should be redacted first).

    Returns:
        dict with keys:
          - sentiment (str): Overall sentiment label
          - confidence_scores (dict): Scores for positive, neutral, negative
          - key_phrases (list): Extracted key phrases
    """
    client = _get_language_client()
    
    # Analyze sentiment
    sentiment_result = client.analyze_sentiment([text])[0]
    sentiment = sentiment_result.sentiment
    confidence_scores = {
        "positive": sentiment_result.confidence_scores.positive,
        "neutral": sentiment_result.confidence_scores.neutral,
        "negative": sentiment_result.confidence_scores.negative,
    }
    
    # Extract key phrases
    key_phrases_result = client.extract_key_phrases([text])[0]
    key_phrases = key_phrases_result.key_phrases
    
    return {
        "sentiment": sentiment,
        "confidence_scores": confidence_scores,
        "key_phrases": key_phrases,
    }


# ---------------------------------------------------------------------------
# Step 1.3 - Intent Classification
# ---------------------------------------------------------------------------
def classify_intent(text: str) -> str:
    """Classify the citizen's intent from complaint text.

    Uses Azure OpenAI to classify text into one of three intents:
      - "report-issue": Reporting a new problem
      - "check-status": Asking about an existing report
      - "ask-question": General question about services

    Args:
        text: Complaint text (should be redacted first).

    Returns:
        str: One of "report-issue", "check-status", "ask-question"
    """
    client = _get_openai_client()
    
    system_prompt = (
        "You are an intent classifier for a city services platform. "
        "Classify the citizen's intent into exactly one of these categories:\n"
        "- report-issue: Citizen is reporting a new problem or issue\n"
        "- check-status: Citizen is asking about the status of an existing report\n"
        "- ask-question: Citizen is asking a general question about services\n\n"
        "Respond with ONLY the intent label (no explanation), "
        "or 'report-issue' if unsure."
    )
    
    response = client.chat.completions.create(
        model=os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        temperature=0.2,
        max_tokens=20,
    )
    
    intent = response.choices[0].message.content.strip().lower()
    
    # Validate and default to report-issue if not recognized
    valid_intents = ["report-issue", "check-status", "ask-question"]
    if intent not in valid_intents:
        intent = "report-issue"
    
    return intent


# ---------------------------------------------------------------------------
# Step 1.4 - Full complaint processing pipeline
# ---------------------------------------------------------------------------
def process_complaint(text: str) -> dict:
    """Run the full NLP pipeline on a text complaint.

    Pipeline order (PII redaction MUST be first):
      1. Redact PII
      2. Analyze sentiment on redacted text
      3. Classify intent on redacted text

    Args:
        text: Raw citizen complaint text.

    Returns:
        dict with keys:
          - redacted_text (str)
          - sentiment (str)
          - confidence_scores (dict)
          - intent (str)
          - key_phrases (list)
          - pii_entities_found (int)
    """
    # Step 1: Redact PII first
    pii_result = redact_pii(text)
    redacted_text = pii_result["redacted_text"]
    pii_entities_found = pii_result["entity_count"]
    
    # Step 2: Analyze sentiment on redacted text
    sentiment_result = analyze_sentiment(redacted_text)
    
    # Step 3: Classify intent on redacted text
    intent = classify_intent(redacted_text)
    
    # Combine all results
    return {
        "redacted_text": redacted_text,
        "sentiment": sentiment_result["sentiment"],
        "confidence_scores": sentiment_result["confidence_scores"],
        "intent": intent,
        "key_phrases": sentiment_result["key_phrases"],
        "pii_entities_found": pii_entities_found,
    }
