"""Apply HKS density changes while preserving optimizer/mesh parameter bindings.

DensityTransactions.remap retains survivor gradients/moments and initializes
children without resizing fixed mesh or spectral buffers.
"""
import torch


class DensityTransactions:
    @torch.no_grad()
    def remap(self, survivors, parents):
        """Retain survivor gradients/moments; initialize child moments and gradients to zero."""
        model, opts = self.model, self.trainer.optimizers
        old_n = model.N_sources
        rows = torch.cat((survivors, parents)); count = len(survivors)
        if (len(rows) < 1 or len(torch.unique(survivors)) != count or
                bool(((rows < 0) | (rows >= old_n)).any())):
            raise ValueError('Invalid density row mapping')
        # Reject unsupported state before replacing any parameter or buffer.
        for name, p in model.named_parameters():
            if name != '_mean_colour' and (p.ndim == 0 or p.shape[0] != old_n):
                raise ValueError('Unsupported non-kernel parameter '+name)
        for opt in opts:
            for group in opt.param_groups:
                for p in group['params']:
                    for key, item in opt.state.get(p, {}).items():
                        if key != 'step' and isinstance(item, torch.Tensor) and item.shape != p.shape:
                            raise ValueError('Unsupported optimizer state '+key)
        for name, buffer in list(model.named_buffers()):
            # Nested mesh/eigensystem buffers are fixed, even if their leading
            # dimension happens to equal the current kernel count.
            if '.' in name: continue
            if name == '_dummy' or buffer.ndim == 0 or buffer.shape[0] != old_n: continue
            value = buffer[rows.to(buffer.device)].clone()
            if name == '_kernel_face_ids': value[count:] = self._state['faces'][parents].to(value)
            setattr(model, name, value)
        for name, p in list(model.named_parameters()):
            if name == '_mean_colour': continue
            if p.shape[0] != old_n: raise ValueError('Unsupported non-kernel parameter '+name)
            value = p[rows].clone()
            if name == '_kernel_locations': value[count:] = self._state['positions'][parents]
            new = torch.nn.Parameter(value, requires_grad=p.requires_grad)
            if p.grad is not None:
                new.grad = torch.cat((p.grad[survivors], torch.zeros_like(p[parents])))
            setattr(model, name, new)
            for opt in opts:
                for group in opt.param_groups:
                    for i, original in enumerate(group['params']):
                        if original is not p: continue
                        state = opt.state.pop(p, {})
                        for key, item in state.items():
                            if key != 'step' and isinstance(item, torch.Tensor):
                                if item.shape != p.shape: raise ValueError('Unsupported optimizer state '+key)
                                state[key] = torch.cat((item[survivors], torch.zeros_like(item[parents])))
                        group['params'][i] = new; opt.state[new] = state
                        if 'face_ids' in group: group['face_ids'][i] = model._kernel_face_ids
        model.N_sources = len(rows)
        if hasattr(model, 'save_barycentric_locations'):
            vertices = self.trainer.mesh.get_face_vertices(model.kernel_face_ids)
            model.save_barycentric_locations(self.trainer.mesh.cartesian_to_barycentric(model.kernel_locations, vertices))
