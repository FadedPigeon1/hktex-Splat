"""Reuse the original UV trainer loop with observable native and HKS adapters.

BaseTrainer.optimise, Adam, GeodesicOpt, samplers and density operations remain
the original implementations. HKS overrides source/batch/forward preparation;
it rebuilds sample support every batch, including after density changes.
This module is imported only by explicit CUDA execution, never CLI previews.
"""
import json
from pathlib import Path
import time

import numpy as np
import torch

from hktex.trainers.uv_texture import UvTextureTrainer
from hktex.modules.utils import KernelInfo
from hktex_splatting.training.surface_adapter import (
    prepare_sample_grid, surface_forward, ValidDensityContributions, ContributionGroups,
)
from hktex_splatting.utils.rng import capture_rng, preserve_rng


# tree_hash, cpu_tree, sampler_state and native_forward are also imported from
# this module by splatting_script/experiments/train_surface.py.
from hktex_splatting.training.training_checks import (
    tree_hash,
    cpu_tree,
    initial_state_difference,
    share_initial_kernel_placement,
    sampler_state,
    batch_identity,
    preserve_feedback_indices,
    native_forward,
    check_sample_gradients,
)


class VerificationComplete(Exception):
    """Stop the inherited loop before its first training forward/optimizer update."""


def reused_gate(verify_dir, initial_identity):
    """Gate report of a passed verify job with this run's exact initial state.

    The caller has already required identical controls (sources, assets,
    software, GPU) via the verify manifest. Here the initial model, RNG,
    sampler and held-out batch must also match, so the verify gate checked
    the same computation; rerunning it would only repeat that work.
    """
    expected = json.loads((verify_dir/'initial_identity.json').read_text())
    if expected != initial_identity:
        raise RuntimeError('Cannot reuse the verify gate: initial identity differs from '+str(verify_dir))
    if not (verify_dir/'result.json').is_file():
        raise RuntimeError('Cannot reuse the verify gate: verify job did not complete in '+str(verify_dir))
    gate = json.loads((verify_dir/'sample_validation.json').read_text())
    gate['reused_from'] = str(verify_dir)
    return gate


class RecordedUvTrainer(UvTextureTrainer):
    """Original UV trainer with receipts; optimise itself is inherited unchanged."""
    backend = 'native'

    def plot_model_histograms(self):
        """Skipped when surface_options['training_plots'] is false."""
        if getattr(self, 'surface_options', {}).get('training_plots', True): return super().plot_model_histograms()

    def plot_errors(self, errors):
        """Skipped when surface_options['training_plots'] is false."""
        if getattr(self, 'surface_options', {}).get('training_plots', True): return super().plot_errors(errors)

    def plot_gradient_norms(self, *args, **kwargs):
        """Skipped when surface_options['training_plots'] is false."""
        if getattr(self, 'surface_options', {}).get('training_plots', True): return super().plot_gradient_norms(*args, **kwargs)

    def attach_run(self, directory, options, expected_initial=None):
        """Bind the run directory and options; optionally set up learned lighting and its optimizer."""
        self.run_dir, self.surface_options = Path(directory), options
        self.expected_initial = expected_initial
        self.step_index, self._initial_recorded, self._step_active = 0, False, False
        self.records = []
        lighting = options.get('lighting') or {}
        self.learned_lighting = None
        if lighting.get('mode') == 'precomputed' and lighting.get('learn'):
            # Per-preset sky SH + light intensities, estimated jointly with the albedo. The
            # inherited loop steps every optimizer in self.optimizers after backward.
            from hktex_splatting.training.learned_lighting import LearnedLighting, activate
            views = self.datamodule.train_dataset.image_views
            self.learned_lighting = LearnedLighting(views.presets, views.light_counts).to(self.device)
            activate(self.learned_lighting)
            # Named groups: hktex density controllers map optimizer groups by name.
            rate = float(lighting.get('learning_rate', 1e-2))
            self._lighting_optimizer = torch.optim.Adam(
                [dict(params=[self.learned_lighting.sky], name='learned_lighting.sky', base_lr=rate),
                 dict(params=[self.learned_lighting.log_lights], name='learned_lighting.log_lights', base_lr=rate)],
                lr=rate, fused=torch.device(self.device).type == 'cuda')
            if lighting.get('material', 'lambert') == 'principled':
                # Global roughness/metallic/specular, own group (same warm-up as the lighting).
                init = lighting.get('material_init', {})
                self.learned_lighting.enable_material(roughness=init.get('roughness', .5), metallic=init.get('metallic', 0.),
                    specular=init.get('specular', .5), diffuse=lighting.get('material_diffuse', 'burley'),
                    learn_metallic=lighting.get('learn_metallic', True), channels=lighting.get('material_channels', ()))
                if lighting.get('learn_material', True):
                    material_rate = float(lighting.get('material_learning_rate', rate))
                    self._lighting_optimizer.add_param_group(dict(params=self.learned_lighting.material_parameters(),
                        name='learned_lighting.material', lr=material_rate, base_lr=material_rate))
                else:
                    for parameter in self.learned_lighting.material_parameters(): parameter.requires_grad_(False)
            if lighting.get('env_map'):
                # Learned equirect environment per preset (replaces the SH sky; own Adam group, same warm-up).
                env = lighting['env_map']
                self.learned_lighting.enable_environment(env['height'], env['width'], threshold=env.get('threshold', 1e-3))
                env_rate = float(env.get('learning_rate', rate))
                self._lighting_optimizer.add_param_group(dict(params=[self.learned_lighting.log_env],
                    name='learned_lighting.environment', lr=env_rate, base_lr=env_rate))
            self.optimizers.append(self._lighting_optimizer)

    def _initial_receipt(self):
        if self._initial_recorded: return
        self.initial_receipt_started_at = time.perf_counter()
        rng = capture_rng(torch, self.device)
        with preserve_rng(torch, self.device):
            # Independent held-out surface batch; no importance-error update.
            from hktex.utils import seed_everything
            seed_everything(self.surface_options['evaluation_seed'])
            evaluation = next(iter(getattr(self.datamodule, '_camera_evaluation_dataset', self.datamodule.train_dataset)))
        snapshot = dict(format='hktex_surface_initial_v1', model=cpu_tree(self.model.state_dict()),
            rng=rng, sampler=cpu_tree(sampler_state(self.datamodule)), evaluation=cpu_tree(evaluation))
        self.initial_identity = {key: tree_hash(snapshot[key]) for key in ('model', 'rng', 'sampler', 'evaluation')}
        self.initialization_receipt = dict(
            policy=('shared-camera-initial-model' if self.surface_options.get('supervision') == 'camera' else 'shared-kernel-placement') if self.surface_options.get('shared_initial_model') else 'independent-replay',
            reference_snapshot=str(self.expected_initial) if self.expected_initial else None,
            model_before_sha256=self.initial_identity['model'], copied_fields=[])
        if self.expected_initial:
            expected = torch.load(self.expected_initial, map_location='cpu', weights_only=False)
            if expected.get('format') != 'hktex_surface_initial_v1':
                raise ValueError('Expected a full-surface initial.pt, not a camera-benchmark snapshot')
            identity = {key: tree_hash(expected[key]) for key in self.initial_identity}
            if self.surface_options.get('shared_initial_model') and all(
                    identity[key] == self.initial_identity[key] for key in ('rng', 'sampler', 'evaluation')):
                camera_initial = self.surface_options.get('supervision') == 'camera'
                fields = ('_kernel_locations', '_kernel_face_ids', '_kernel_colours', '_mean_colour') if camera_initial else ('_kernel_locations', '_kernel_face_ids')
                proposal = {key: snapshot['model'][key] for key in fields
                            if key in snapshot['model']}
                copied = share_initial_kernel_placement(self.model, expected['model'], self.optimizers,
                    include_colours=camera_initial)
                if copied:
                    with (self.run_dir/'initial_kernel_proposal.pt').open('xb') as stream: torch.save(proposal, stream)
                    self.initialization_receipt['copied_fields'] = copied
                    snapshot['model'] = cpu_tree(self.model.state_dict())
                    self.initial_identity['model'] = tree_hash(snapshot['model'])
            if identity != self.initial_identity:
                mismatched = [key for key in identity if identity[key] != self.initial_identity[key]]
                report = dict(actual_identity=self.initial_identity, expected_identity=identity,
                    mismatched_components=mismatched, expected_snapshot=str(self.expected_initial),
                    **initial_state_difference({key: snapshot[key] for key in mismatched},
                                              {key: expected[key] for key in mismatched}))
                with (self.run_dir/'initial_actual.pt').open('xb') as stream: torch.save(snapshot, stream)
                (self.run_dir/'initial_mismatch.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
                raise RuntimeError('Initial model/RNG/sample pool/held-out batch mismatch before any update; '
                    'differing components='+str(mismatched)+'; see initial_mismatch.json and initial_actual.pt')
            self.evaluation_batch = expected['evaluation']
        else:
            self.evaluation_batch = snapshot['evaluation']
            with (self.run_dir/'initial.pt').open('xb') as stream: torch.save(snapshot, stream)
        self.initialization_receipt['model_after_sha256'] = self.initial_identity['model']
        (self.run_dir/'initialization.json').write_text(json.dumps(self.initialization_receipt, indent=2)+'\n')
        (self.run_dir/'initial_identity.json').write_text(json.dumps(self.initial_identity, indent=2)+'\n')
        reuse = self.surface_options.get('reuse_gate')
        if reuse:
            gate = reused_gate(Path(reuse), self.initial_identity)
        else:
            gate = check_sample_gradients(self, self.evaluation_batch, self.backend,
                                         self.surface_options['verify_samples'])
        self.strict_render_gate_passed = gate['passed']
        self.diagnostic_render_variation = gate.get('diagnostic_accepted', False)
        self.native_approximation_accepted=gate.get('approximation_accepted',False)
        self.gpu_operator_checks_passed=gate.get('gpu_operator_checks_passed',gate['passed'])
        (self.run_dir/'sample_validation.json').write_text(json.dumps(gate, indent=2, allow_nan=False)+'\n')
        if not (gate['passed'] or self.diagnostic_render_variation or self.native_approximation_accepted):
            raise RuntimeError('Validation failed: '+', '.join(gate.get('failed_checks', ['RGB/gradient consistency']))+
                '; see sample_validation.json (native_candidate_replay), kernel_support_failure.pt or render_gate_failure.pt')
        self._initial_recorded = True
        self.initial_receipt_seconds = time.perf_counter()-self.initial_receipt_started_at
        if self.surface_options['verify_only']: raise VerificationComplete()
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self.training_start = time.perf_counter()

    def _begin_step(self):
        self._initial_receipt()
        learned = getattr(self, 'learned_lighting', None)
        if learned is not None:
            # Optional warm-up: lighting stays at its initial value for the first steps.
            lighting = self.surface_options['lighting']
            warm = self.step_index < int(lighting.get('warmup', 0))
            for group in self._lighting_optimizer.param_groups: group['lr'] = 0. if warm else group['base_lr']
            if learned.geometry and learned.geometry_trainable and learned.refreshed_at != self.step_index and \
                    self.step_index % int(lighting.get('visibility_refresh', 100)) == 0:
                # Shadows follow the current light estimate (piecewise constant in between).
                learned.refresh_visibility(self.datamodule.train_dataset.image_views)
                learned.refreshed_at = self.step_index
        self._step_active = True
        self._step_start = time.perf_counter()
        self._before_count = self.model.N_sources
        self._before_parameters = tuple(id(parameter) for parameter in self.model.parameters())

    def prepare_knn(self, save_barycentric=True):
        """Start step bookkeeping, then run the original kernel preparation."""
        self._begin_step()
        return super().prepare_knn(save_barycentric=save_barycentric)

    def prepare_batch(self, data):
        """Record the batch identity and drop camera-only keys before the original preparation."""
        if self._step_active:
            self._batch_identity = batch_identity(data)
        inputs = {k:v for k,v in data.items() if not k.startswith('_camera_')}
        return preserve_feedback_indices(super().prepare_batch(inputs), data)

    def compute_loss(self, colours, gt_colours, data=None):
        """Original loss plus optional learned-lighting priors; records the step loss."""
        result = super().compute_loss(colours, gt_colours, data=data)
        learned = getattr(self, 'learned_lighting', None)
        if learned is not None:
            lighting = self.surface_options.get('lighting') or {}
            weight = float(lighting.get('sky_l2_weight', 0.))
            env = lighting.get('env_map')
            if env:
                # Environment-map priors (training loss only): smooth log radiance, pull towards its mean.
                smooth, l2 = learned.environment_prior()
                if float(env.get('smooth_weight', 0.)): result = (result[0]+float(env['smooth_weight'])*smooth, *result[1:])
                if float(env.get('l2_weight', 0.)): result = (result[0]+float(env['l2_weight'])*l2, *result[1:])
                weight = 0.  # the SH sky is unused (frozen) with an environment map
            if weight:
                # Smooth-sky prior: penalise the order-2 SH band of every learned sky (training loss only).
                result = (result[0]+weight*learned.sky[:, 4:9].square().sum(), *result[1:])
            albedo_weight = float(lighting.get('albedo_l1_weight', 0.))
            if albedo_weight:
                # Piecewise-constant albedo prior: albedo = mean colour + kernel residual colours, so
                # L1 on the residuals favours few deviations from one base colour (training loss only).
                residual = self.model._kernel_colours
                if residual.shape[1] > 3: residual = residual[:, :3]  # material channels are not albedo
                result = (result[0]+albedo_weight*residual.abs().mean(), *result[1:])
        if self._step_active: self._recorded_loss = result[0].detach()
        return result

    def forward_knn(self, data):
        """Original native material field, followed by the optional shared shader.

        With material channels the field is [P, 3+K]; split_material moves the raw
        channels to data['material_raw'] before shading (see training.material_channels)."""
        from hktex_splatting.rendering.reference_mesh import shade_batch
        from hktex_splatting.training.material_channels import split_material
        colours, *aux = super().forward_knn(data)
        colours = split_material(colours, data, self.model)
        return shade_batch(colours, data, self.surface_options.get('lighting')), *aux

    def reset_knn(self):
        """After the original reset, append this step's trajectory record."""
        super().reset_knn()
        if not getattr(self, '_step_active', False): return
        row = dict(step=self.step_index, loss=float(self._recorded_loss),
            kernel_count_before=self._before_count, kernel_count_after=self.model.N_sources,
            parameters_replaced=self._before_parameters != tuple(id(parameter) for parameter in self.model.parameters()),
            batch_sha256=self._batch_identity, host_step_seconds=time.perf_counter()-self._step_start)
        # The original loop already reads loss.item() before this callback.
        if not np.isfinite(row['loss']): raise RuntimeError('Nonfinite original-loop training loss')
        self.records.append(row)
        encoded = json.dumps(row, allow_nan=False)+'\n'
        stream = getattr(self, '_trajectory_stream', None)
        if stream is not None and not stream.closed:
            stream.write(encoded)
            if (self.step_index+1) % 128 == 0 or row['parameters_replaced']:
                stream.flush()
        else:
            with (self.run_dir/'trajectory.jsonl').open('a') as stream: stream.write(encoded)
        self.step_index += 1
        self._step_active = False


class HksUvTrainer(RecordedUvTrainer):
    """Original optimisation lifecycle using HKS on packed surface samples."""
    backend = 'hybrid'

    def configure(self, datamodule, **kwargs):
        """Original configure, then wrap density controllers to consume HKS contributions."""
        super().configure(datamodule, **kwargs)
        from hktex.density_controllers.importance_pruning import ImportancePruningController
        from hktex.density_controllers.error_densification import ErrorDensificationController
        if any(not isinstance(dc, (ImportancePruningController, ErrorDensificationController))
               for dc in self.density_controllers):
            raise ValueError('HKS surface adapter supports the original pruning/error-densification controllers only')
        self.density_controllers = [ValidDensityContributions(dc, self.model) for dc in self.density_controllers]
        for bridge in self.density_controllers:
            if type(bridge.controller) is ImportancePruningController:
                bridge.accumulation_option = 'accumulation_interval'
                bridge.accumulator_names = ('_hit_accumulator', '_contrib_accumulator')
            elif type(bridge.controller) is ErrorDensificationController:
                bridge.accumulation_option = 'error_accumulation_interval'
                bridge.accumulator_names = ('_error_accumulator',)

    def prepare_knn(self, save_barycentric=True):
        """Prepare kernel barycentrics for the HKS renderer; native KNN fields stay unset."""
        self._begin_step()
        vertices = self.mesh.get_face_vertices(self.model.kernel_face_ids)
        bary = self.mesh.cartesian_to_barycentric(self.model.kernel_locations, vertices)
        if save_barycentric: self.model.save_barycentric_locations(bary)
        # Consumed once by this update's renderer, never retained after a step.
        self._hks_prepared_source_geometry = (vertices, bary, self.model.kernel_locations,
            self.model.kernel_locations._version, self.model.kernel_face_ids,
            self.model.kernel_face_ids._version, torch.is_grad_enabled())
        return KernelInfo(vert_idx=vertices, barycentric_coords=bary, albo_evecs=None, mass=None)

    def prepare_batch(self, data):
        """Move the batch to the device with its HKS camera or sample geometry."""
        self._batch_identity = batch_identity(data)
        optimized = self.surface_options.get('surface_adapter') in ('optimized', 'aggressive', 'direct')
        if optimized:
            if not hasattr(self, '_contribution_groups'): self._contribution_groups = ContributionGroups()
            self._contribution_groups.clear()
            for controller in self.density_controllers:
                controller.group_cache = self._contribution_groups
                controller.skip_inactive = self.surface_options.get('surface_adapter') in ('aggressive', 'direct')
        if '_camera_ids' in data:
            from hktex_splatting.training.camera_supervision import cpu_array
            prepared = self._move_to_device({k:v for k,v in data.items() if not k.startswith('_camera_')})
            device_camera=data.get('_camera_device',False)
            prepared['_camera_ids'] = data['_camera_ids'] if device_camera else cpu_array(data['_camera_ids'])
            prepared['_camera_bary'] = data['_camera_bary'] if device_camera else cpu_array(data['_camera_bary'])
            if device_camera:
                prepared['_camera_device']=True
                if '_camera_pixels' in data:prepared['_camera_pixels']=data['_camera_pixels']
            if '_camera_frame' in data:prepared['_camera_frame']=data['_camera_frame']
            if '_camera_key' in data: prepared['_camera_key'] = data['_camera_key']
            return prepared
        if self.surface_options.get('surface_adapter') == 'direct':
            # Original sampler IDs are already on the CPU; barycentrics go to
            # the GPU once with the batch, without a NumPy/grid round trip.
            host_ids = data['face_id'].detach().cpu().numpy().copy()
            prepared = self._move_to_device(data)
            prepared['_hks_host_ids'] = host_ids
            return preserve_feedback_indices(prepared, data)
        grid, inverse = prepare_sample_grid(data['face_id'].detach().cpu().numpy(),
            data['bary'].detach().cpu().numpy(), grouped=optimized)
        prepared = self._move_to_device(data)
        prepared['_hks_grid'] = grid
        prepared['_hks_inverse'] = inverse
        return preserve_feedback_indices(prepared, data)

    def forward_knn(self, data):
        """HKS forward; returns [k, P, 1] top-k contributions only when a density controller needs them."""
        inactive_original = all(not controller.needs_contributions(self.step_index)
                                for controller in self.density_controllers)
        if inactive_original:
            return surface_forward(self, data), None, None, None
        rgb, tape = surface_forward(self, data, trace=True)
        # The original callback contract is [k,P,1]. Ignore tape padding beyond
        # the configured inner width; retain sentinels until the density bridge.
        width = self.model.cfg.knn_inner_k or self.model.N_sources
        indices = tape['top'][:, :width].T[..., None].detach()
        weights = tape['weights'][:, :width].T[..., None].detach()
        return rgb, None, indices, weights
