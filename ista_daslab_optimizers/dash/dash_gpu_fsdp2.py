import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from .dash_gpu import DashGpu
from ..ista_optimizer import ISTAOptimizer


class DashGpuFSDP2(DashGpu):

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
            local_p = p.to_local().detach()
            if self.is_state_initialized:
                g = p.grad

                if not isinstance(g, DTensor) or g.placements != p.placements or g.device_mesh != p.device_mesh:
                    raise RuntimeError(f"Missing or mismatched gradient for parameter with index {index}")

                local_p.grad = g.to_local() # for compatibility to be able to use p.grad in DashGpuProcessors

            # function from DashGpu returns (index, group, state, p, psq, psq2d)
            yield index, group, self.state[p], local_p, local_p, local_p if ndim == 2 else None

    def _optim_set_contains_dim(self, num_dims):
        return bool(self.buckets[num_dims])

    def sync_params(self):
        pass

    @torch.no_grad()
    def init_optimizer_states(self):
        super().init_optimizer_states()

        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank != 0:
            return

        groups = {}
        for _, _, _, p in self.buckets[2]:
            key = (tuple(p.shape), tuple(p.to_local().shape))
            groups.setdefault(key, []).append(p)

        lines = [
            f"[DashGpuFSDP2 | rank {rank}] Requested block size B={self.config.block_size}",
            f"{'Weight':<14} {'Local shard':<14} {'Layers':>6}",
            f"{'B':>6} {'Full blocks':>12} Remainders",
        ]

        for ((R, C), (r, c)), params in groups.items():
            shape = self.state[params[0]]["dash_shape"]
            full, rest = shape.Gfull, shape.Grest
            n = len(params)

            tail = f"{n * rest.b} of shape ({rest.m}, {rest.n})" if rest else "-"

            lines.append(f"{f'({R},{C})':<14} {f'({r},{c})':<14} {n:>6} {full.m:>6} {n * full.b:>12} {tail}")

        if self.dash_processor_1d is not None:
            proc = self.dash_processor_1d
            block = proc.shape_stacked.Gfull

            lines.append(f"1D | {proc.shape_raw.b} layers | local length={proc.shape_raw.m} | B={block.m} | blocks={block.b}")

        print("\n".join(lines), flush=True)