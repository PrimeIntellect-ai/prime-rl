"""Load DCP checkpoints without running code from them: ``.metadata`` and the non-tensor items are pickles, so they
are decoded by unpicklers that build only allowlisted types (DCP metadata classes and dtypes; tensors and plain
containers) and refuse every other global."""

import io
import pickle
from typing import Any

import torch
from torch.distributed.checkpoint import DefaultLoadPlanner, FileSystemReader
from torch.distributed.checkpoint._traverse import set_element
from torch.distributed.checkpoint.metadata import Metadata, StorageMeta
from torch.distributed.checkpoint.planner import ReadItem

_METADATA_GLOBALS = frozenset(
    {
        *(
            ("torch.distributed.checkpoint.metadata", name)
            for name in (
                "Metadata",
                "MetadataIndex",
                "StorageMeta",
                "TensorStorageMetadata",
                "BytesStorageMetadata",
                "ChunkStorageMetadata",
                "TensorProperties",
                "_MEM_FORMAT_ENCODING",
            )
        ),
        ("torch.distributed.checkpoint.filesystem", "_StorageInfo"),
        ("torch.serialization", "_get_layout"),
        ("torch", "Size"),
        ("pathlib", "PosixPath"),
        *(("torch", name) for name, value in vars(torch).items() if isinstance(value, torch.dtype)),
    }
)


class _MetadataUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _METADATA_GLOBALS:
            raise pickle.UnpicklingError(f"DCP metadata holds {module}.{name}, which is not a DCP metadata type")
        return super().find_class(module, name)


def load_dcp_metadata(raw: bytes) -> Metadata:
    """Decode a DCP ``.metadata`` file, refusing every global but the types DCP metadata is made of."""
    metadata = _MetadataUnpickler(io.BytesIO(raw)).load()
    if not isinstance(metadata, Metadata):
        raise pickle.UnpicklingError(f"DCP metadata decoded to a {type(metadata).__name__}, not a Metadata")
    return metadata


class SafeFileSystemReader(FileSystemReader):
    """A ``FileSystemReader`` that decodes ``.metadata`` with ``load_dcp_metadata``."""

    def read_metadata(self, *args: Any, **kwargs: Any) -> Metadata:
        path = self._get_metadata_path(kwargs.get("rank"))
        with self.fs.create_stream(path, "rb") as metadata_file:
            metadata = load_dcp_metadata(metadata_file.read())
        if getattr(metadata, "storage_meta", None) is None:
            metadata.storage_meta = StorageMeta()
        metadata.storage_meta.load_id = self.load_id
        return metadata


class SafeLoadPlanner(DefaultLoadPlanner):
    """A ``DefaultLoadPlanner`` that decodes non-tensor items weights-only, and refuses one stored where the state dict
    holds a tensor."""

    def load_bytes(self, read_item: ReadItem, value: io.BytesIO) -> None:
        fqn = read_item.dest_index.fqn
        if isinstance(self.state_dict[fqn], torch.Tensor):
            raise ValueError(f"The checkpoint stores {fqn} as bytes, but it is a tensor")
        loaded = torch.load(value, weights_only=True)
        if self.flatten_state_dict:
            set_element(self.original_state_dict, self.mappings[fqn], loaded)
        else:
            self.state_dict[fqn] = loaded
