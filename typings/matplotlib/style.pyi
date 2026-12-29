from contextlib import AbstractContextManager
from pathlib import Path

def context(style: Path) -> AbstractContextManager[None]: ...
