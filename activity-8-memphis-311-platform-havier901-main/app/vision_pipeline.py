"""
Vision pipeline for Memphis 311 inspection photo intake.
Reuses patterns from Activity 4 (Inspector Vision).

Processes inspection photos through:
  1. Photo classification (category + confidence)
  2. Finding description (severity assessment)
"""
import os

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Lazy client initialization
# ---------------------------------------------------------------------------
_openai_client = None


def _get_openai_client():
    """Lazily initialize the Azure OpenAI client for vision tasks."""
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
# Step 2.1 - Photo Classification
# ---------------------------------------------------------------------------
def classify_photo(image_path: str) -> dict:
    """Classify an inspection photo into a city issue category.

    Sends the image to GPT-4o as a base64-encoded attachment and asks
    it to classify the issue type (e.g., Pothole, Graffiti, Streetlight,
    Trash/Litter, Sidewalk Damage, Other).

    Args:
        image_path: Path to the inspection photo file.

    Returns:
        dict with keys:
          - category (str): Issue category label
          - confidence (float): Classification confidence (0.0-1.0)
          - tags (list): Descriptive tags for the photo content
    """
    import json
    import re
    from app.utils import encode_image_base64
    
    client = _get_openai_client()
    image_data = encode_image_base64(image_path)
    
    response = client.chat.completions.create(
        model=os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o"),
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are an expert city inspector. Classify this image "
                            "into ONE of these categories: Pothole, Graffiti, Streetlight, "
                            "Trash/Litter, Sidewalk Damage, or Other. "
                            "Respond ONLY with valid JSON (no markdown, no extra text) with keys: "
                            "category (str), confidence (float 0.0-1.0), tags (list of strings)."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                    },
                ],
            }
        ],
        temperature=0.2,
        max_tokens=200,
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
                    "category": "Pothole",
                    "confidence": 0.7,
                    "tags": ["unknown"],
                }
        else:
            result = {
                "category": "Pothole",
                "confidence": 0.7,
                "tags": ["unknown"],
            }
    
    return result


# ---------------------------------------------------------------------------
# Step 2.2 - Finding Description
# ---------------------------------------------------------------------------
def describe_finding(image_path: str) -> dict:
    """Generate a description and severity assessment for an inspection photo.

    Sends the image to GPT-4o and asks for a human-readable description
    of the finding along with a severity rating.

    Args:
        image_path: Path to the inspection photo file.

    Returns:
        dict with keys:
          - description (str): Human-readable finding description
          - severity (str): One of "low", "medium", "high", "critical"
    """
    import json
    import re
    from app.utils import encode_image_base64
    
    client = _get_openai_client()
    image_data = encode_image_base64(image_path)
    
    response = client.chat.completions.create(
        model=os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o"),
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are an expert city inspector. Describe this issue in 2-3 "
                            "sentences and rate its severity as one of: low, medium, high, critical. "
                            "Respond ONLY with valid JSON (no markdown, no extra text) with keys: "
                            "description (str), severity (str)."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                    },
                ],
            }
        ],
        temperature=0.2,
        max_tokens=300,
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
                    "description": "Issue detected in inspection photo",
                    "severity": "medium",
                }
        else:
            result = {
                "description": "Issue detected in inspection photo",
                "severity": "medium",
            }
    
    return result


# ---------------------------------------------------------------------------
# Step 2.3 - Full photo processing pipeline
# ---------------------------------------------------------------------------
def process_photo(image_path: str) -> dict:
    """Run the full vision pipeline on an inspection photo.

    Pipeline:
      1. Classify the photo into a category
      2. Generate a description and severity assessment

    Args:
        image_path: Path to the inspection photo file.

    Returns:
        dict with keys:
          - category (str)
          - confidence (float)
          - tags (list)
          - description (str)
          - severity (str)
    """
    # Step 1: Classify the photo
    classification = classify_photo(image_path)
    
    # Step 2: Describe the finding
    description = describe_finding(image_path)
    
    # Combine results
    return {
        "category": classification.get("category"),
        "confidence": classification.get("confidence"),
        "tags": classification.get("tags", []),
        "description": description.get("description"),
        "severity": description.get("severity"),
    }
