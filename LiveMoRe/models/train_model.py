import importlib
import torch
from collections import OrderedDict
from copy import deepcopy
from os import path as osp
from tqdm import tqdm
from pyiqa import create_metric
from models.archs import define_network
from models.base_model import BaseModel
from utils import get_root_logger, imwrite, tensor2img
from utils.numerics import named_tensors, require_finite


loss_module = importlib.import_module('models.losses')


class TrainModel(BaseModel):

    def __init__(self, opt):
        super().__init__(opt)
        self.net_d = None
        self.use_gan = False
        self.use_amp = bool(opt.get('train', {}).get('amp', False)) and self.device.type == 'cuda'
        dtype_name = opt.get('train', {}).get('amp_dtype', 'float16')
        if dtype_name not in ('float16', 'bfloat16'):
            raise ValueError('train.amp_dtype must be float16 or bfloat16')
        self.amp_dtype = getattr(torch, dtype_name)
        if self.use_amp and self.amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise ValueError('This GPU does not support bfloat16 AMP')
        self.amp_scaler = torch.amp.GradScaler(
            'cuda', enabled=self.use_amp and self.amp_dtype == torch.float16)
        self.grad_clip_norm = float(opt.get('train', {}).get('grad_clip_norm', 0.0))
        if self.grad_clip_norm < 0:
            raise ValueError('train.grad_clip_norm must be nonnegative')
        self.numeric_debug_interval = int(opt.get("train", {}).get("numeric_debug_interval", 100))
        self._monitor_active = False
        self._activation_stats = {}
        self.current_iter = 0
        self.sample_paths = None

        # Define networks.
        self.net_g = define_network(deepcopy(opt['network_g']))
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)

        if self.opt.get('network_d'):
            self.net_d = define_network(deepcopy(self.opt['network_d']))
            self.net_d = self.model_to_device(self.net_d)
            self.print_network(self.net_d)

        # Load pretrained models.
        load_path = self.opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            self.load_network(self.net_g, load_path,
                              self.opt['path'].get('strict_load_g', False))
        if self.opt.get('network_d'):
            load_path = self.opt['path'].get('pretrain_network_d', None)
            if load_path is not None:
                self.load_network(self.net_d, load_path,
                                  self.opt['path'].get('strict_load_d', False))

        if self.is_train:
            self.init_training_settings()

        self._numeric_hooks = []
        self._install_numeric_hooks()

        self.metrics = {}
        val_opt = opt['val']
        if val_opt.get('metrics') is not None:
            for name, metric_opt in val_opt['metrics'].items():
                mopt = deepcopy(metric_opt)
                metric_type = mopt.pop('type').lower()
                mopt['device'] = self.device

                if metric_type in ('psnr', 'ssim'):
                    mopt.setdefault('test_y_channel', True)
                    mopt.setdefault('color_space', 'ycbcr')

                self.metrics[name] = create_metric(metric_type, **mopt)

    def _build_loss(self, train_opt, opt_key, attr_name):
        if train_opt.get(opt_key):
            loss_type = train_opt[opt_key].pop('type')
            loss_cls = getattr(loss_module, loss_type)
            setattr(self, attr_name,
                    loss_cls(**train_opt[opt_key]).to(self.device))

    def init_training_settings(self):
        self.net_g.train()
        if self.net_d is not None:
            self.net_d.train()
        train_opt = self.opt['train']

        # define losses
        self._build_loss(train_opt, 'pixel_opt', 'cri_pix')
        self._build_loss(train_opt, 'pixel_color_opt', 'cri_pix_color')
        self._build_loss(train_opt, 'perceptual_opt', 'cri_perceptual')
        self._build_loss(train_opt, 'ssim_opt', 'cri_ssim')
        self._build_loss(train_opt, 'color_opt', 'cri_color')
        self._build_loss(train_opt, 'lpips_opt', 'cri_lpips')
        self._build_loss(train_opt, 'flow_opt', 'cri_flow')
        self._build_loss(train_opt, 'CoBi_opt', 'cri_CoBi')
        self.temporal_aux_weights = train_opt.get('temporal_aux_weights', {})
        if any(float(v) < 0 for v in self.temporal_aux_weights.values()):
            raise ValueError('Temporal auxiliary loss weights must be nonnegative')
        self.hrba_warp_weight = float(train_opt.get('hrba_warp_loss_weight', 0.0))
        if self.net_d is not None and train_opt.get('gan_opt') is None:
            raise ValueError('network_d requires train.gan_opt.')
        if self.net_d is None and train_opt.get('gan_opt') is not None:
            raise ValueError('train.gan_opt requires network_d.')

        if self.net_d is not None:
            gan_opt = train_opt['gan_opt']
            gan_type = train_opt['gan_opt'].pop('type')
            cri_gan_cls = getattr(loss_module, gan_type)
            self.cri_gan = cri_gan_cls(
                gan_opt['gan_type'],
                loss_weight=gan_opt['gan_weight'],
                real_label_val=1.0,
                fake_label_val=0.0
            ).to(self.device)
            self.use_gan = True

        if train_opt.get('gp_opt'):
            self.gp_weight = train_opt['gp_opt'].pop('loss_weight')

        if self.use_gan:
            self.net_g_pretrain_steps = train_opt.get('net_g_pretrain_steps', 0)
            self.net_d_steps = train_opt.get('net_d_steps', 1) or 1
            self.net_d_init_steps = train_opt.get('net_d_init_steps', 0) or 0

        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        logger = get_root_logger()
        for k, v in self.net_g.named_parameters():
            if v.requires_grad:
                logger.info(f'add {k} to update list')
                optim_params.append(v)
            else:
                logger.warning(f'Params {k} will not be optimized.')

        # optimizer g
        optim_type = train_opt['optim_g'].pop('type')
        if optim_type == 'Adam':
            self.optimizer_g = torch.optim.Adam(optim_params,
                                                **train_opt['optim_g'])
        elif optim_type == 'Muon':
            try:
                from muon import MuonWithAuxAdam
            except ImportError as exc:
                raise ImportError(
                    'Muon optimizer requires the standalone muon.py module. '
                    'Install/vendor that module or change train.optim_g.type '
                    'to Adam.'
                ) from exc
            lr = train_opt['optim_g']['lr']
            hidden_weights = [p for p in optim_params if p.ndim >= 2]
            hidden_gains_biases = [p for p in optim_params if p.ndim < 2]
            param_groups = [
                dict(params=hidden_weights, use_muon=True,
                     lr=10 * lr, weight_decay=0.001),
                dict(params=hidden_gains_biases, use_muon=False,
                     lr=lr, betas=(0.9, 0.99), weight_decay=0.001),
            ]
            self.optimizer_g = MuonWithAuxAdam(param_groups)
        else:
            raise NotImplementedError(
                f'optimizer {optim_type} is not supported yet.')
        self.optimizers.append(self.optimizer_g)

        # optimizer d
        if self.net_d is not None:
            if train_opt.get('optim_d') is None:
                raise ValueError('network_d requires train.optim_d.')
            optim_type = train_opt['optim_d'].pop('type')
            if optim_type == 'Adam':
                self.optimizer_d = torch.optim.Adam(self.net_d.parameters(),
                                                    **train_opt['optim_d'])
            else:
                raise NotImplementedError(
                    f'optimizer {optim_type} is not supported yet.')
            self.optimizers.append(self.optimizer_d)

    def feed_data(self, data):
        self.sample_paths = data.get('gt_path', data.get('lq_path'))
        self.lq = data['lq'].to(self.device)
        self.gt = data['gt'].to(self.device)
        self.ref = data['ref'].to(self.device)
        self.gt_low = data['gt_low'].to(self.device)
        require_finite([(key, getattr(self, key)) for key in ('lq', 'gt', 'ref', 'gt_low')],
                       self._numeric_context('input'))

    def _numeric_context(self, stage):
        return (f'{stage}; iter={self.current_iter}, samples={self.sample_paths}, '
                f'amp={self.use_amp}, dtype={self.amp_dtype}, '
                f'scale={self.amp_scaler.get_scale()}')

    def _install_numeric_hooks(self):
        def make_hook(name):
            def hook(module, inputs, output):
                if self._monitor_active:
                    tensors = list(named_tensors(output, name))
                    require_finite(tensors, self._numeric_context('activation'))
                    for key, value in tensors:
                        self._activation_stats['absmax_' + key.replace('.', '_')] = value.detach().abs().max()
            return hook
        for name, module in self.get_bare_model(self.net_g).named_modules():
            if name in ('mtaf', 'hdpm', 'rta.retrieval', 'rta.swca', 'rta.local_refinement', 'rta.texture_fusion',
                        'refinement.body.patch_embed', 'refinement.body.norm', 'refinement.body',
                        'refinement.body.layers.0', 'refinement.body.layers.1',
                        'refinement.body.layers.1.conv', 'refinement.body.layers.1.patch_embed'):
                self._numeric_hooks.append(module.register_forward_hook(make_hook(name)))

    def _backward_step(self, loss, optimizer, network, loss_dict, label):
        require_finite([(label + '_total', loss)], self._numeric_context('loss'))
        if self.amp_scaler.is_enabled() and self.amp_scaler.get_scale() < 1.0:
            raise FloatingPointError(self._numeric_context('AMP scale fell below 1; use BF16 or FP32'))
        self.amp_scaler.scale(loss).backward()
        self.amp_scaler.unscale_(optimizer)
        params = [p for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        try:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                params, self.grad_clip_norm or float('inf'), error_if_nonfinite=True)
        except RuntimeError as exc:
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(self._numeric_context(label + ' gradient norm is non-finite')) from exc
        self.amp_scaler.step(optimizer)
        self.amp_scaler.update()
        require_finite(list(network.named_parameters()), self._numeric_context(label + ' parameters after step'))
        require_finite(list(named_tensors(list(optimizer.state.values()), label + '_optimizer')),
                       self._numeric_context(label + ' optimizer after step'))
        loss_dict[label + '_grad_norm'] = grad_norm.detach()
        if self._activation_stats:
            restoration = getattr(self.get_bare_model(network), 'target_restoration', None)
            if restoration is not None:
                for branch in ('body', 'residual', 'gate'):
                    gradients = [p.grad.detach().float().square().sum()
                                 for p in getattr(restoration, branch).parameters() if p.grad is not None]
                    if gradients:
                        loss_dict['restore_' + branch + '_grad_norm'] = torch.stack(gradients).sum().sqrt()


    def _accumulate_generator_losses(self, loss_dict):
        l_g_total = 0
        if hasattr(self, 'cri_pix'):
            l_g_pix = self.cri_pix(self.output, self.gt)
            l_g_total += l_g_pix
            loss_dict['l_g_pix'] = l_g_pix
        if hasattr(self, 'cri_pix_color'):
            l_g_pix_color = self.cri_pix_color(self.output_low, self.gt_low)
            l_g_total += l_g_pix_color
            loss_dict['l_g_pix_color'] = l_g_pix_color
        if hasattr(self, 'cri_perceptual'):
            l_g_perceptual = self.cri_perceptual(self.output_low,
                                                 self.gt_low)
            l_g_total += l_g_perceptual
            loss_dict['l_g_perceptual'] = l_g_perceptual
        if hasattr(self, 'cri_ssim'):
            l_g_ssim = self.cri_ssim(self.output_low, self.gt_low)
            l_g_total += l_g_ssim
            loss_dict['l_g_ssim'] = l_g_ssim
        if hasattr(self, 'cri_color'):
            l_g_color = self.cri_color(self.output, self.gt)
            l_g_total += l_g_color
            loss_dict['l_g_color'] = l_g_color
        if hasattr(self, 'cri_lpips'):
            l_g_lpips = self.cri_lpips(self.output, self.gt)
            l_g_total += l_g_lpips
            loss_dict['l_g_lpips'] = l_g_lpips
        if hasattr(self, 'cri_CoBi'):
            l_g_CoBi = self.cri_CoBi(self.output, self.gt)
            l_g_total += l_g_CoBi
            loss_dict['l_g_CoBi'] = l_g_CoBi
        if self.hrba_warp_weight > 0 and self.hrba_aux is not None:
            l_g_warp = self.hrba_aux['warp_loss'] * self.hrba_warp_weight
            l_g_total += l_g_warp
            loss_dict['l_g_hrba_warp'] = l_g_warp
            for key in ('flow_mean', 'flow_p95', 'confidence_mean', 'valid_ratio'):
                loss_dict['hrba_' + key] = self.hrba_aux[key]
        if hasattr(self, 'cri_flow'):
            l_g_flow = self.cri_flow(self.aligned_lrs, self.mid_frame)
            l_g_total += l_g_flow
            loss_dict['l_g_flow'] = l_g_flow
        aux = self.get_bare_model(self.net_g).mtaf.last_aux
        for key, weight in self.temporal_aux_weights.items():
            if key not in aux:
                raise RuntimeError(f'Missing MTAF temporal task: {key}')
            value = aux[key] * float(weight)
            loss_dict['l_g_temporal_' + key] = value
            l_g_total += value
        return l_g_total

    def _optimize_generator(self, loss_dict, use_gan_loss=False):
        self.optimizer_g.zero_grad()
        l_g_total = self._accumulate_generator_losses(loss_dict)

        if use_gan_loss:
            fake_g_pred = self.net_d(self.output)
            l_g_gan = self.cri_gan(fake_g_pred, True, is_disc=False)
            l_g_total += l_g_gan
            loss_dict['l_g_gan'] = l_g_gan

        require_finite(list(loss_dict.items()), self._numeric_context('generator losses'))
        self._backward_step(l_g_total, self.optimizer_g, self.net_g, loss_dict, 'g')

    def _optimize_discriminator(self, loss_dict):
        self.optimizer_d.zero_grad()
        for p in self.net_d.parameters():
            p.requires_grad = True

        real_d_pred = self.net_d(self.gt)
        l_d_real = self.cri_gan(real_d_pred, True, is_disc=True)
        loss_dict['l_d_real'] = l_d_real
        loss_dict['out_d_real'] = torch.mean(real_d_pred.detach())

        fake_d_pred = self.net_d(self.output.detach())
        l_d_fake = self.cri_gan(fake_d_pred, False, is_disc=True)
        loss_dict['l_d_fake'] = l_d_fake
        loss_dict['out_d_fake'] = torch.mean(fake_d_pred.detach())

        l_d_total = l_d_real + l_d_fake
        require_finite(list(loss_dict.items()), self._numeric_context('discriminator losses'))
        self._backward_step(l_d_total, self.optimizer_d, self.net_d, loss_dict, 'd')

    def optimize_parameters(self, step):
        self.current_iter = step
        self._activation_stats = {}
        self._monitor_active = step == 1 or (self.numeric_debug_interval > 0 and step % self.numeric_debug_interval == 0)
        bare = self.get_bare_model(self.net_g)
        for module in (bare.mtaf, bare.rta.local_refinement, bare.rta.texture_fusion):
            module.record_diagnostics = self._monitor_active
        try:
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype,
                                enabled=self.use_amp):
                self.output, self.output_low = self.net_g(self.lq, self.ref)
        finally:
            self._monitor_active = False
        require_finite([('output', self.output), ('output_low', self.output_low)],
                       self._numeric_context('training forward'))
        self.hrba_aux = self.net_g.get_hrba_aux() if hasattr(self.net_g, "get_hrba_aux") else None

        if self.use_amp:
            self.output = self.output.float()
            self.output_low = self.output_low.float()

        loss_dict = OrderedDict()
        if not self.use_gan:
            self._optimize_generator(loss_dict)
        elif step <= self.net_g_pretrain_steps:
            self._optimize_generator(loss_dict)
        else:
            self._optimize_discriminator(loss_dict)

            for p in self.net_d.parameters():
                p.requires_grad = False

            if (step - self.net_g_pretrain_steps) % self.net_d_steps == 0 and (
                    step - self.net_g_pretrain_steps) > self.net_d_init_steps:
                self._optimize_generator(loss_dict, use_gan_loss=True)

        if self._activation_stats:
            for name in ('mtaf', 'rta.local_refinement', 'rta.texture_fusion', 'rta.swca'):
                module = bare.get_submodule(name)
                grads = [p.grad.detach().float().square().sum() for p in module.parameters() if p.grad is not None]
                if grads:
                    loss_dict['grad_' + name] = torch.stack(grads).sum().sqrt()
                loss_dict.update(getattr(module, 'last_stats', {}))
            for name, module in (
                    ('temporal_flow', bare.mtaf.levels[0].flow_head),
                    ('temporal_dtam', bare.mtaf.levels[0].motion[0].q_pw),
                    ('ref_offset', bare.rta.local_refinement.offset[-1]),
                    ('ref_descriptor', bare.rta.local_refinement.target_desc)):
                if module.weight.grad is not None:
                    loss_dict['grad_' + name] = module.weight.grad.detach().float().norm()
        loss_dict.update(self._activation_stats)
        restoration = getattr(self.get_bare_model(self.net_g), 'target_restoration', None)
        if restoration is not None:
            loss_dict.update(restoration.last_stats)
        enhancer = self.get_bare_model(self.net_g).hdpm
        loss_dict['hvi_k'] = enhancer.hvi.current_k.detach().mean()
        loss_dict['color_gate_mean'] = enhancer.last_color_gate.mean()
        require_finite(list(loss_dict.items()), self._numeric_context('diagnostics'))
        self.log_dict = self.reduce_loss_dict(loss_dict)
        if self.use_amp:
            self.log_dict['amp_scale'] = self.amp_scaler.get_scale()

    def test(self):
        was_training = self.net_g.training
        self.net_g.eval()
        try:
            with torch.no_grad():
                self.output, self.output_low = self.net_g(self.lq, self.ref)
            require_finite([('output', self.output), ('output_low', self.output_low)],
                           self._numeric_context('validation forward'))
        finally:
            self.net_g.train(was_training)

    def _to_metric_tensor(self, image):
        return (torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1).unsqueeze(0)
                .to(self.device).float() / 255.0)

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        logger = get_root_logger()
        logger.info('Only support single GPU validation.')
        self.nondist_validation(dataloader, current_iter, tb_logger, save_img)

    def nondist_validation(self, dataloader, current_iter, tb_logger,
                           save_img):
        self.current_iter = current_iter
        logger = get_root_logger()
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metrics') is not None
        if with_metrics:
            self.metric_results = {
                metric: 0
                for metric in self.opt['val']['metrics'].keys()
            }
        pbar = tqdm(total=len(dataloader), unit='image')

        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data['gt_path'][0]))[0]
            self.feed_data(val_data)
            self.test()
            visuals = self.get_current_visuals()
            visual_imgs = {}
            for item in visuals:
                visual_imgs[item] = tensor2img(visuals[item])
                # Release per-image tensors early to reduce validation memory.
                if hasattr(self, item):
                    delattr(self, item)
            torch.cuda.empty_cache()

            if with_metrics:
                for name, metric in self.metrics.items():
                    output_tensor = self._to_metric_tensor(visual_imgs['output'])
                    gt_tensor = self._to_metric_tensor(visual_imgs['gt'])
                    if self.opt['val'].get('crop_border'):
                        border_pixels = self.opt['val']['crop_border']
                        _, _, h, w = output_tensor.shape
                        output_tensor = output_tensor[:, :,
                                                      border_pixels:h - border_pixels,
                                                      border_pixels:w - border_pixels]
                        gt_tensor = gt_tensor[:, :,
                                              border_pixels:h - border_pixels,
                                              border_pixels:w - border_pixels]
                    result = metric(output_tensor, gt_tensor)
                    require_finite([(name, result)], self._numeric_context('validation metric'))
                    logger.info(f'{name}_{img_name}: {result.item()}')
                    self.metric_results[name] += result.item()

            if save_img:
                if self.opt['is_train']:
                    save_img_path = osp.join(self.opt['path']['visualization'],
                                             str(current_iter),
                                             f'{img_name}_{current_iter}.png')
                else:
                    if self.opt['val']['suffix']:
                        save_img_path = osp.join(
                            self.opt['path']['visualization'], dataset_name,
                            f'{img_name}_{self.opt["val"]["suffix"]}.png')
                    else:
                        save_img_path = osp.join(
                            self.opt['path']['visualization'], dataset_name,
                            f'{img_name}.png')
                for item in visual_imgs:
                    imwrite(visual_imgs[item],
                            save_img_path.replace('.png', f'_{item}.png'))

            pbar.update(1)
            pbar.set_description(f'Test {img_name}')
        pbar.close()

        if with_metrics:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= (idx + 1)

            self._log_validation_metric_values(current_iter, dataset_name,
                                               tb_logger)

    def _log_validation_metric_values(self, current_iter, dataset_name,
                                      tb_logger):
        log_str = f'Validation {dataset_name}\n'
        for metric, value in self.metric_results.items():
            log_str += f'\t # {metric}: {value:.4f}\n'
        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(f'metrics/{metric}', value, current_iter)

    def get_current_visuals(self):
        out_dict = OrderedDict()
        for item in self.opt['val']['visuals']:
            out_dict[item] = getattr(self, item).detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):
        self.save_network(self.net_g, 'net_g', current_iter)
        if self.net_d is not None:
            self.save_network(self.net_d, 'net_d', current_iter)
        self.save_training_state(epoch, current_iter)
