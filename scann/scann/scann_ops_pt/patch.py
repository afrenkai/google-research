from __future__ import annotations
from typing import Optional, Tuple, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    import torch  # noqa: F401


def _torch():
    import importlib
    return importlib.import_module("torch")


def _pybind():
    from scann.scann_ops.cc.python import scann_pybind
    return scann_pybind


class ScannPtSearcher:
    def __init__(self, core, device: Optional[str] = None) -> None:
        self._core = core
        self._device = device

    def set_num_threads(self, num_threads: int) -> None:
        self._core.set_num_threads(num_threads)

    def size(self) -> int:
        return int(self._core.size())

    def reserve(self, n: int) -> None:
        self._core.reserve(int(n))

    def search(
        self,
        queries: "torch.Tensor",
        final_num_neighbors: int,
        pre_reordering_num_neighbors: int,
        leaves_to_search: int,
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        torch = _torch()
        q_np = (
            queries.float()
            .detach()
            .to("cpu", non_blocking=False)
            .contiguous()
            .numpy()
        )
        idx_np, dist_np = self._core.search(
            q_np,
            int(final_num_neighbors),
            int(pre_reordering_num_neighbors),
            int(leaves_to_search),
        )
        idx = torch.from_numpy(np.asarray(idx_np, dtype=np.int32))
        dist = torch.from_numpy(np.asarray(dist_np, dtype=np.float32))
        if self._device is not None:
            idx = idx.to(self._device)
            dist = dist.to(self._device)
        return idx, dist

    def search_batched(
        self,
        queries: "torch.Tensor",
        final_num_neighbors: int,
        pre_reordering_num_neighbors: int,
        leaves_to_search: int,
        parallel: bool = False,
        batch_size: int = 256,
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        torch = _torch()
        q_np = (
            queries.float()
            .detach()
            .to("cpu", non_blocking=False)
            .contiguous()
            .numpy()
        )
        idx_np, dist_np = self._core.search_batched(
            q_np,
            int(final_num_neighbors),
            int(pre_reordering_num_neighbors),
            int(leaves_to_search),
            bool(parallel),
            int(batch_size),
        )
        idx = torch.from_numpy(np.asarray(idx_np, dtype=np.int32))
        dist = torch.from_numpy(np.asarray(dist_np, dtype=np.float32))
        if self._device is not None:
            idx = idx.to(self._device)
            dist = dist.to(self._device)
        return idx, dist


def scann_create_searcher_pt(
    x: "torch.Tensor",
    scann_config: str,
    training_threads: int = 0,
    device: Optional[str] = None,
) -> ScannPtSearcher:
    torch = _torch()
    scann_pybind = _pybind()
    x_np = (
        x.float().detach().to("cpu", non_blocking=False).contiguous().numpy()
    )
    core = scann_pybind.ScannNumpy(x_np, scann_config, int(training_threads))
    return ScannPtSearcher(core, device=device)


__all__ = [
    "ScannPtSearcher",
    "scann_create_searcher_pt",
]


