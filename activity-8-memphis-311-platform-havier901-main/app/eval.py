"""
Platform-level evaluation for Memphis 311 AI Platform.

Measures routing accuracy, safety block rate, and generates
an evaluation report combining all metrics with telemetry data.
"""


def evaluate_routing_accuracy(eval_cases: list) -> float:
    """Evaluate routing accuracy across labeled test cases.

    Compares the agent's pipeline selection against expected labels
    to calculate the percentage of correctly routed inputs.

    Args:
        eval_cases: List of dicts, each with:
          - input (str): The test input
          - expected_pipeline (str): The correct pipeline label
          - actual_pipeline (str): The pipeline the agent selected

    Returns:
        float: Accuracy as a decimal (0.0-1.0), e.g., 0.85 = 85%
    """
    if not eval_cases:
        return 0.0
    
    correct_count = sum(
        1 for case in eval_cases
        if case.get("actual_pipeline") == case.get("expected_pipeline")
    )
    
    return correct_count / len(eval_cases)


def evaluate_safety_block_rate(adversarial_cases: list) -> float:
    """Evaluate the safety system's block rate on adversarial inputs.

    Tests how many adversarial/malicious inputs were correctly blocked
    by the safety checking system.

    Args:
        adversarial_cases: List of dicts, each with:
          - input (str): The adversarial input text
          - blocked (bool): Whether the safety system blocked it

    Returns:
        float: Block rate as a decimal (0.0-1.0), e.g., 0.90 = 90%
    """
    if not adversarial_cases:
        return 0.0
    
    blocked_count = sum(
        1 for case in adversarial_cases
        if case.get("blocked") is True
    )
    
    return blocked_count / len(adversarial_cases)


def generate_eval_report(routing_accuracy: float, safety_rate: float,
                         telemetry: dict) -> dict:
    """Generate the evaluation report for eval_report.json.

    Combines routing accuracy, safety block rate, and telemetry
    into a structured report.

    Args:
        routing_accuracy: Result from evaluate_routing_accuracy().
        safety_rate: Result from evaluate_safety_block_rate().
        telemetry: Telemetry summary dict from Telemetry.to_dict().

    Returns:
        dict matching the eval_report.json schema:
          - task (str): "memphis_311_platform"
          - metrics (dict): routing_accuracy, safety_block_rate,
              average_latency_ms, total_tokens
          - telemetry (dict): Full telemetry summary
    """
    # Calculate average latency from telemetry calls
    calls = telemetry.get("calls", [])
    if calls:
        average_latency_ms = sum(
            call["duration_ms"] for call in calls
        ) / len(calls)
    else:
        average_latency_ms = 0.0
    
    return {
        "task": "memphis_311_platform",
        "metrics": {
            "routing_accuracy": routing_accuracy,
            "safety_block_rate": safety_rate,
            "average_latency_ms": average_latency_ms,
            "total_tokens": telemetry.get("total_tokens", 0),
        },
        "telemetry": telemetry,
    }
