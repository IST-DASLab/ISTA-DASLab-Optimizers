from collections import defaultdict

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from .dash_config import DashConfig
from .processors import DashGpuProcessor2D, DashGpuProcessor1D
from .dash_gpu import DashGpu
from ..ista_optimizer import ISTAOptimizer

STATE_PROCESSOR_2D = "dash_layer_processor_2D"

class DashGpuFSDP2(DashGpu):
    def __init__(self, param_groups, lr, weight_decay, config: DashConfig):
        super().__init__(param_groups, lr=lr, weight_decay=weight_decay, config=config)
        self.dash_processor_1d: DashGpuProcessor1D = None
        self.dash_processor_2d: DashGpuProcessor2D = None

    @torch.no_grad()
    def create_param_buckets(self):
        self.buckets = {1: [], 2: []}
        params = ISTAOptimizer.loop_params(self, check_grad=False)

        for index, (group, state, p) in enumerate(params):
            if not p.requires_grad:
                continue

            if not isinstance(p, DTensor) or any(t.is_partial() for t in p.placements):
                raise ValueError(f"Expected fully sharded parameters")

            shard = p.to_local()

            if not shard.numel():
                continue

            if p.ndim == 2:
                state["local_block_size"] = min(self.config.block_size, *shard.shape)

            self.buckets[p.ndim].append((index, group, p))

    @torch.no_grad()
    def get_ndim_params_from_current_bucket(self, ndim):
        for index, group, p in self.buckets[ndim]:
            g = p.grad

            if not isinstance(g, DTensor) or g.placements != p.placements or g.device_mesh != p.device_mesh:
                raise RuntimeError(f"Missing or mismatched gradient for parameter with index {index}")

            local_p = p.to_local().detach()
            local_p.grad = g.to_local() # for compatibility to be able to use p.grad in DashGpuProcessors

            # function from DashGpu returns (index, group, state, p, psq, psq2d)
            yield index, group, self.state[p], local_p, local_p, local_p if ndim == 2 else None

    def _optim_set_contains_dim(self, num_dims):
        return bool(self.buckets[num_dims])

    def sync_params(self):
        pass