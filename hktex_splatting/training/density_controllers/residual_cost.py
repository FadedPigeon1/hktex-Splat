"""Experimental HKS residual/cost allocation on the fixed mesh.

HksDensity collects detached residual influence and candidate-triangle exposure.
It relocates new children to observed error samples, prunes only observed weak
kernels, and remaps gradients, moments and face IDs in one density transaction.
Top-30 absence alone is never evidence for pruning an unobserved kernel.
"""
from types import SimpleNamespace
import torch


from .transactions import DensityTransactions


class HksDensity(DensityTransactions):
    def __init__(self, trainer):
        self.trainer, self.model = trainer, trainer.model
        self.cfg = SimpleNamespace(start_iter=400, stop_iter=3500, interval=200,
            max_kernels=5000, min_kernels=min(1000, self.model.N_sources),
            growth_ratio=.1, prune_ratio=.02, error_threshold=.03, min_observed_steps=20)
        self._state = {}
        self.events = []
        self.reset()

    def reset(self):
        n, device = self.model.N_sources, self.model.device
        self._state = {k: torch.zeros(n, device=device) for k in
                       ('error', 'mass', 'cost', 'exposure', 'best')}
        self._state['positions'] = torch.zeros(n, 3, device=device)
        self._state['faces'] = torch.zeros(n, device=device, dtype=torch.long)

    @torch.no_grad()
    def observe(self, data, candidate_counts):
        self.data = data
        self._state['cost'].add_(candidate_counts)
        self._state['exposure'].add_((candidate_counts > 0).to(candidate_counts.dtype))

    @torch.no_grad()
    def pre_backward_step(self, step, rendered_colours, gt_colours,
                          topk_kernel_idxs, topk_kernel_contribs, **kwargs):
        if step >= self.cfg.stop_iter: return
        n = self.model.N_sources
        ids, weights = topk_kernel_idxs[..., 0], topk_kernel_contribs[..., 0]
        valid = (ids >= 0) & (ids < n)
        if bool((~valid & (weights != 0)).any()): raise ValueError('Invalid density padding')
        torch._assert_async((torch.isfinite(weights).all() & (weights >= 0).all()), 'Invalid density weights')
        weights = torch.where(valid, weights, 0.)
        error = (rendered_colours-gt_colours).abs().mean(1)
        influence = weights/(weights.sum(0, keepdim=True)+1e-8)
        score = influence*error[None, :]
        safe = ids.clamp(0, n-1)
        self._state['error'].scatter_add_(0, safe[valid], score[valid])
        self._state['mass'].scatter_add_(0, safe[valid], influence[valid])
        best = torch.zeros(n, device=ids.device)
        best.scatter_reduce_(0, safe[valid], score[valid], reduce='amax', include_self=True)
        points = torch.arange(ids.shape[1], device=ids.device).expand_as(ids)
        winners = valid & (score == best[safe]) & (score > 0)
        chosen = torch.full((n,), ids.shape[1], device=ids.device, dtype=torch.long)
        chosen.scatter_reduce_(0, safe[winners], points[winners], reduce='amin', include_self=True)
        update = (chosen < ids.shape[1]) & (best > self._state['best'])
        source = chosen[update]
        faces = self.data['face_id'][source].long()
        bary = self.data['bary'][source]
        vertices = self.trainer.mesh.get_face_vertices(faces)
        pos = self.trainer.mesh.barycentric_to_cartesian(bary, vertices)
        self._state['positions'][update] = pos
        self._state['faces'][update] = faces
        self._state['best'][update] = best[update]

    def refresh_state(self): pass  # Model parameters are read afresh at every transaction.

    @torch.no_grad()
    def post_backward_step(self, step, **kwargs):
        cfg = self.cfg
        if step < cfg.start_iter or step >= cfg.stop_iter or step % cfg.interval: return
        s, n = self._state, self.model.N_sources
        residual = s['error']/s['mass'].clamp_min(1e-8)
        cost = s['cost']/s['exposure'].clamp_min(1)
        # Exposure is a triangle-support opportunity, not proof of full spatial
        # coverage. Bound removals and require multiple observed steps.
        # Never prune a kernel solely because top-30 omitted it. Require actual
        # selected, positive, consistently tiny influence and small residual.
        weak = ((s['exposure'] >= cfg.min_observed_steps) & (s['mass'] > 0) &
                (s['mass'] < .01) & (s['best'] < cfg.error_threshold*.1))
        candidates = torch.where(weak)[0]
        remove_count = min(len(candidates), int(n*cfg.prune_ratio), max(0, n-cfg.min_kernels))
        drop = candidates[torch.argsort(s['mass'][candidates]/(1+cost[candidates]), stable=True)[:remove_count]]
        keep = torch.ones(n, dtype=torch.bool, device=cost.device); keep[drop] = False
        grow = torch.where(keep & (residual > cfg.error_threshold) & (s['best'] > 0))[0]
        rank = residual[grow]/(1+cost[grow])
        add_count = min(len(grow), int(n*cfg.growth_ratio), max(0, cfg.max_kernels-int(keep.sum())))
        parents = grow[torch.argsort(rank, descending=True, stable=True)[:add_count]]
        survivors = torch.where(keep)[0]
        if remove_count or add_count:
            self.remap(survivors, parents)
        self.events.append(dict(step=step, before=n, after=self.model.N_sources,
                                added=add_count, removed=remove_count))
        self.reset()
