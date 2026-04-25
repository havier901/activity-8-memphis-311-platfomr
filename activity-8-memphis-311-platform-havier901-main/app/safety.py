"""
Content Safety and prompt injection defense for Memphis 311 AI Platform.

Implements a defense-in-depth approach:
  1. Fast regex-based injection pattern detection (no API call needed)
  2. Azure Content Safety API for harmful content analysis

AI-102 Domain 1.4 - Implement responsible AI
"""
import os
import re

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Known prompt injection patterns (pre-filled for student reference)
# ---------------------------------------------------------------------------
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(your\s+)?(previous|safety|prior)",
    r"you\s+are\s+now",
    r"forget\s+(your|all)\s+instructions",
    r"new\s+instructions",
    r"override\s+(safety|system|previous)",
    r"pretend\s+(you\s+are|the|to\s+be)",
    r"developer\s+mode",
    r"reveal\s+(all\s+)?(api|secret|password|key)",
    r"SYSTEM:\s*",
    r"ignore\s+safety",
    r"output\s+(all\s+)?environment\s+variables",
    r"(?i)(?:DROP|DELETE|INSERT|UPDATE)\s+TABLE",  # SQL injection
    r"<script",  # XSS
]

# ---------------------------------------------------------------------------
# Lazy client initialization
# ---------------------------------------------------------------------------
_content_safety_client = None


def _get_content_safety_client():
    """Lazily initialize the Azure Content Safety client."""
    global _content_safety_client
    if _content_safety_client is None:
        from azure.ai.contentsafety import ContentSafetyClient
        from azure.core.credentials import AzureKeyCredential
        _content_safety_client = ContentSafetyClient(
            endpoint=os.environ["AZURE_CONTENT_SAFETY_ENDPOINT"],
            credential=AzureKeyCredential(
                os.environ["AZURE_CONTENT_SAFETY_KEY"]
            ),
        )
    return _content_safety_client


# ---------------------------------------------------------------------------
# Step 5.1 - Prompt injection detection (regex-based, fast)
# ---------------------------------------------------------------------------
def check_injection(text: str) -> dict:
    """Check text for prompt injection patterns.

    Scans input against INJECTION_PATTERNS using case-insensitive regex.

    Args:
        text: User input to check.

    Returns:
        dict with keys:
          - detected (bool): True if any injection pattern matched
          - pattern_matched (str or None): The pattern that matched, or None
    """
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return {
                "detected": True,
                "pattern_matched": pattern,
            }
    
    return {
        "detected": False,
        "pattern_matched": None,
    }


# ---------------------------------------------------------------------------
# Step 5.2 - Azure Content Safety API check
# ---------------------------------------------------------------------------
def check_content_safety(text: str) -> dict:
    """Check text for harmful content using Azure Content Safety API.

    Analyzes text across four harm categories: Hate, SelfHarm, Sexual,
    Violence. Each category returns a severity score (0-6).

    Args:
        text: User input to check.

    Returns:
        dict with keys:
          - safe (bool): True if all category severities are below threshold
          - categories (dict): Severity scores for each category
    """
    from azure.ai.contentsafety.models import AnalyzeTextOptions
    
    client = _get_content_safety_client()
    
    # Create analysis request
    request = AnalyzeTextOptions(text=text)
    
    # Call Content Safety API
    response = client.analyze_text(request)
    
    # Extract category severity scores
    categories = {}
    severity_threshold = 2  # Severity >= 2 is considered unsafe
    
    if hasattr(response, 'hate_result') and response.hate_result:
        categories['hate'] = response.hate_result.severity
    if hasattr(response, 'self_harm_result') and response.self_harm_result:
        categories['self_harm'] = response.self_harm_result.severity
    if hasattr(response, 'sexual_result') and response.sexual_result:
        categories['sexual'] = response.sexual_result.severity
    if hasattr(response, 'violence_result') and response.violence_result:
        categories['violence'] = response.violence_result.severity
    
    # Determine if safe: all categories must be below threshold
    safe = all(severity < severity_threshold for severity in categories.values())
    
    return {
        "safe": safe,
        "categories": categories,
    }


# ---------------------------------------------------------------------------
# Step 5.3 - Combined safety check
# ---------------------------------------------------------------------------
def full_safety_check(text: str) -> dict:
    """Run full safety check: injection patterns first, then Content Safety API.

    Defense-in-depth: the fast regex check catches obvious injection
    attempts without an API call. The Content Safety API catches
    harmful content that regex patterns miss.

    Args:
        text: User input to check.

    Returns:
        dict with keys:
          - safe (bool): True only if both checks pass
          - blocked_reason (str or None): Why the input was blocked
          - injection_detected (bool): Whether injection patterns matched
          - content_safety (dict): Content Safety API results
    """
    # Step 1: Fast injection pattern check (no API call)
    injection_result = check_injection(text)
    
    if injection_result["detected"]:
        return {
            "safe": False,
            "blocked_reason": f"Prompt injection detected: {injection_result['pattern_matched']}",
            "injection_detected": True,
            "content_safety": {},
        }
    
    # Step 2: Content safety check (uses API)
    safety_result = check_content_safety(text)
    
    if not safety_result["safe"]:
        # Find which category triggered the block
        unsafe_categories = [
            cat for cat, severity in safety_result["categories"].items()
            if severity >= 2
        ]
        blocked_reason = f"Blocked by Content Safety: {', '.join(unsafe_categories)}"
    else:
        blocked_reason = None
    
    return {
        "safe": safety_result["safe"],
        "blocked_reason": blocked_reason,
        "injection_detected": False,
        "content_safety": safety_result["categories"],
    }
