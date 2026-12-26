"""Unpickle data from outside the process into an exact allowlist of globals."""

import pickle
from typing import IO, Any


class AllowlistUnpickler(pickle.Unpickler):
    """An unpickler that refuses every global but the exact ``(module, name)`` pairs in ``allowed`` before importing
    anything, never a whole module, since pickle resolves a dotted name inside one."""

    def __init__(self, file: IO[bytes], allowed: frozenset[tuple[str, str]], *, source: str, allowed_kind: str):
        super().__init__(file)
        self.allowed = allowed
        self.source = source
        self.allowed_kind = allowed_kind

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in self.allowed:
            raise pickle.UnpicklingError(f"{self.source} holds {module}.{name}, which is not {self.allowed_kind}")
        return super().find_class(module, name)
