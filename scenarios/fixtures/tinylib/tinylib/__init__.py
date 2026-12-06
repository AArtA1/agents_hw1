"""tinylib: configuration loading and retries."""
from .config import DEFAULT_TIMEOUT, load_config
from .retry import DEFAULT_RETRIES, retry

__all__ = ["DEFAULT_RETRIES", "DEFAULT_TIMEOUT", "load_config", "retry"]
