"""
Operational telemetry for Memphis 311 AI Platform.

Tracks timing, token usage, and errors across all pipeline calls
to support monitoring and optimization of AI workloads.
"""
import time


class Telemetry:
    """Track timing, token usage, and errors across pipeline calls.

    Usage:
        telemetry = Telemetry()
        start = time.time()
        # ... run pipeline ...
        telemetry.record_call("text", (time.time() - start) * 1000, tokens=150)
        summary = telemetry.to_dict()
    """

    def __init__(self):
        """Initialize telemetry tracking state."""
        self.start_time = time.time()
        self.calls = []
        self.errors = []
        self.total_tokens = 0

    def record_call(self, pipeline: str, duration_ms: float,
                    tokens: int = 0):
        """Record a successful pipeline call.

        Args:
            pipeline: Name of the pipeline (e.g., "text", "photo", "question").
            duration_ms: Call duration in milliseconds.
            tokens: Number of tokens consumed (default: 0).
        """
        self.calls.append({
            "pipeline": pipeline,
            "duration_ms": duration_ms,
            "tokens": tokens,
            "timestamp": time.time(),
        })
        self.total_tokens += tokens

    def record_error(self, pipeline: str, error: str):
        """Record a pipeline error.

        Args:
            pipeline: Name of the pipeline where the error occurred.
            error: Error message or description.
        """
        self.errors.append({
            "pipeline": pipeline,
            "error": error,
            "timestamp": time.time(),
        })

    def to_dict(self) -> dict:
        """Export telemetry as a summary dictionary.

        Returns:
            dict with keys:
              - total_duration_ms (float): Time since init in ms
              - call_count (int): Number of recorded calls
              - error_count (int): Number of recorded errors
              - total_tokens (int): Sum of all tokens consumed
              - calls (list): All recorded call details
              - errors (list): All recorded error details
        """
        total_duration_ms = (time.time() - self.start_time) * 1000
        
        return {
            "total_duration_ms": total_duration_ms,
            "call_count": len(self.calls),
            "error_count": len(self.errors),
            "total_tokens": self.total_tokens,
            "calls": self.calls,
            "errors": self.errors,
        }
