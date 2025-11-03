"""Phoenix Observability Integration"""
import os
from contextlib import contextmanager
from typing import Optional

from phoenix.otel import register

# Initialize Phoenix tracer on module import
collector_endpoint = os.getenv("COLLECTOR_ENDPOINT", "phoenix:4317")
tracer_provider = register(
    project_name="agentic-rag",
    endpoint=collector_endpoint,
    auto_instrument=True,
)
tracer = tracer_provider.get_tracer(__name__)


@contextmanager
def create_span(name: str, attributes: Optional[dict] = None):
    """Context manager for creating monitoring spans"""
    with tracer.start_as_current_span(name) as span:
        if attributes and span:
            for key, value in attributes.items():
                if value is not None:
                    span.set_attribute(key, str(value))
        yield span


def trace_function(name: str):
    """Decorator for tracing functions"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            with create_span(name, {"function": func.__name__}):
                return func(*args, **kwargs)
        return wrapper
    return decorator

