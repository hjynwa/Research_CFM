"""BasicSR training and inference for the codebook interpolation model."""
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path

import torch
from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.models.base_model import BaseModel
from basicsr.utils.dist_util import master_only
from basicsr.utils.registry import MODEL_REGISTRY

from cfm.assets import build_assets
from cfm.checkpoint import atomic_torch_save, build_stage2_meta, load_stage2_checkpoint, save_stage2_checkpoint
from cfm.config import resolve_network, validate_options
from cfm.image_ops import check_pair_alignment, crop_to_original, pad_to_factor, valid_latent_mask
from cfm.path import LinearCodePath
from cfm.sampler import CodebookFlowSampler


@MODEL_REGISTRY.register()
class CFMModel(BaseModel):
    def __init__(self, opt):
        opt = deepcopy(opt)
        for key, value in (('num_gpu', 0), ('dist', False), ('rank', 0), ('world_size', 1),
                           ('is_train', False), ('find_unused_parameters', False)):
            opt.setdefault(key, value)
        super().__init__(opt)
        validate_options(opt)
        self.stage1, self.metadata, spec, self.retrieval = build_assets(opt, self.device)
        self.geometry = self.retrieval.geometry
        start_probability = float(opt.get('flow', {}).get('start_probability', .25))
        self.path = LinearCodePath(self.retrieval, start_probability)
        self.sampler = CodebookFlowSampler(self.retrieval, opt.get('sampling', {}).get('num_steps', 4))

        network_opt = resolve_network(opt, spec)
        self.meta = build_stage2_meta(self.metadata, network_opt,
                                      opt.get('geometry', {}).get('eps', 1e-8), start_probability)
        net = build_network(network_opt)
        pretrained = opt.get('path', {}).get('pretrain_network_g')
        if pretrained is not None:
            load_stage2_checkpoint(net, pretrained, self.meta)
        else:
            net.initialize_condition_from_stage1(self.stage1)
        self.net_g = self.model_to_device(net)
        # Avoid DataParallel scattering a global codebook across devices.
        # Dataset-derived tensors passed to net_g all have a batch dimension.
        self.print_network(self.net_g)
        self.lq = self.gt = self.output = self.pred_indices = None
        if self.is_train:
            self.init_training_settings()
        else:
            self.net_g.eval()

    def init_training_settings(self):
        self.net_g.train()
        train = self.opt['train']
        self.loss = build_loss({'type': 'DisplacementLoss'}).to(self.device)
        bare = self.get_bare_model(self.net_g)
        encoder_params = list(bare.conditioner.encoder.parameters()) + list(bare.conditioner.quant_conv.parameters())
        pretrained_ids = {id(p) for p in encoder_params}
        new_params = [p for p in bare.parameters() if id(p) not in pretrained_ids]
        assert not pretrained_ids.intersection(id(p) for p in self.stage1.parameters())
        optimizer = deepcopy(train['optim_g'])
        optimizer_type = optimizer.pop('type')
        lr = float(optimizer.pop('lr'))
        groups = [
            {'params': new_params, 'lr': lr},
            {'params': encoder_params, 'lr': lr * float(train.get('encoder_lr_scale', .1))},
        ]
        # BasicSR 1.4.2 BaseModel.get_optimizer supports Adam only.
        if optimizer_type == 'AdamW':
            self.optimizer_g = torch.optim.AdamW(groups, lr=lr, **optimizer)
        else:
            self.optimizer_g = self.get_optimizer(optimizer_type, groups, lr, **optimizer)
        self.optimizers.append(self.optimizer_g)
        self.setup_schedulers()
        self.grad_clip_norm = float(train.get('grad_clip_norm', 1.))

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        self.gt = data['gt'].to(self.device) if 'gt' in data else None
        self.lq_path = data.get('lq_path')
        self.sample_id = data.get('sample_id', self.lq_path)
        if self.gt is not None:
            check_pair_alignment(self.lq, self.gt)

    def optimize_parameters(self, current_iter):
        if self.gt is None:
            raise ValueError('CFM training requires HQ targets')
        self.net_g.train()
        self.optimizer_g.zero_grad(set_to_none=True)
        with torch.no_grad():
            lq, pad = pad_to_factor(self.lq, self.stage1.f)
            gt, _ = pad_to_factor(self.gt, self.stage1.f)
            source = self.stage1.encode_indices(lq).indices
            target = self.stage1.encode_indices(gt).indices
            sample = self.path.sample(source, target)
            valid = valid_latent_mask(pad.original_hw, source.shape[-2:], self.stage1.f).to(self.device)

        pred = self.net_g(lq, sample.current, sample.source, sample.time, tuple(source.shape[-2:]))
        loss = self.loss(pred, sample.target, valid)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite displacement loss at iter {current_iter}')
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip_norm)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f'Non-finite gradient at iter {current_iter}')
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict(OrderedDict(
            l_displacement=loss.detach(),
            grad_norm=grad_norm.detach(),
            mean_t=sample.time.mean(),
            source_time_ratio=(sample.time == 0).float().mean(),
            teacher_code_accuracy=(sample.current_indices[:, valid] == target[:, valid]).float().mean(),
        ))

    @torch.no_grad()
    def prepare_inference(self, lq):
        padded, pad = pad_to_factor(lq, self.stage1.f)
        source = self.stage1.encode_indices(padded).indices
        bare = self.get_bare_model(self.net_g)
        condition = bare.encode_condition(padded, tuple(source.shape[-2:]))
        return source, condition, pad

    @torch.no_grad()
    def sample_prepared(self, source, condition, steps=None, return_trace=False, feedback=True):
        sampler = self.sampler if steps is None else CodebookFlowSampler(self.retrieval, steps)
        bare = self.get_bare_model(self.net_g)
        return sampler.sample(bare.predict_displacement, source, condition, return_trace, feedback)

    @torch.no_grad()
    def decode(self, indices, pad):
        return crop_to_original(self.stage1.decode_indices(indices), pad).clamp(0, 1)

    @torch.no_grad()
    def test(self, steps=None, return_trace=None, feedback=True):
        was_training = self.net_g.training
        self.net_g.eval()
        try:
            source, condition, self.pad_info = self.prepare_inference(self.lq)
            trace = self.opt.get('sampling', {}).get('return_trace', False) if return_trace is None else return_trace
            self.sample_result = self.sample_prepared(source, condition, steps, trace, feedback)
            self.pred_indices = self.sample_result.indices
            self.output = self.decode(self.pred_indices, self.pad_info)
            return self.output
        finally:
            self.net_g.train(was_training)

    def get_current_visuals(self):
        result = OrderedDict(lq=self.lq.detach().cpu(), result=self.output.detach().cpu())
        if self.gt is not None:
            result['gt'] = self.gt.detach().cpu()
        return result

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img=False):
        from cfm.validation import evaluate
        directory = Path(self.opt['path']['visualization']) / dataloader.dataset.opt['name'] / str(current_iter)
        report = evaluate(self, dataloader, directory, save_img=save_img)
        if tb_logger:
            for name, value in report['runs'][f'steps_{self.sampler.num_steps}'][-1].items():
                if isinstance(value, (int, float)):
                    tb_logger.add_scalar(f'{dataloader.dataset.opt["name"]}/{name}', value, current_iter)
        return report

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img=False):
        # BasicSR's val loader is unsharded. The bare model allows rank-zero
        # evaluation without DDP broadcast collectives.
        torch.distributed.barrier()
        try:
            if self.opt['rank'] == 0:
                return self.nondist_validation(dataloader, current_iter, tb_logger, save_img)
        finally:
            torch.distributed.barrier()

    @master_only
    def save(self, epoch, current_iter):
        name = 'latest' if current_iter == -1 else str(current_iter)
        path = Path(self.opt['path']['models']) / f'net_g_{name}.pth'
        save_stage2_checkpoint(self.get_bare_model(self.net_g), str(path), self.meta)
        if current_iter != -1:
            state = {
                'epoch': epoch, 'iter': current_iter, 'cfm_meta': self.meta,
                'optimizers': [o.state_dict() for o in self.optimizers],
                'schedulers': [s.state_dict() for s in self.schedulers],
            }
            atomic_torch_save(state, str(Path(self.opt['path']['training_states']) / f'{current_iter}.state'))

    def resume_training(self, resume_state):
        if resume_state.get('cfm_meta') != self.meta:
            raise ValueError('CFM training state does not match the current Stage-1, network or training path')
        super().resume_training(resume_state)
