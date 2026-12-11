import torch
from torch import nn
from torch.nn import functional as F

from detectron2.utils.registry import Registry

SCHEDULE_REGISTRY = Registry("SCHEDULE_REGISTRY")

def build_schedule(params, **kwargs):
    return SCHEDULE_REGISTRY.get(params.SCHEDULE)(params, **kwargs)


@SCHEDULE_REGISTRY.register()
class GaussianDiffusion(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = params
        self.snr_scale = params.SNR_SCALE
        self.self_conditioning_prob = params.SELF_CONDITIONING_PROB
        self.replace_input_box = params.REPLACE_INPUT_BOX
        self.sample_eta = params.SAMPLE_ETA
        self.sample_steps = params.SAMPLE_STEP
    
    def gamma(self, t, ns=0.0002, ds=0.00025):
        return torch.cos(((t + ns) / (1 + ds)) * torch.pi / 2) ** 2
    
    def q_sample(self, x_start, t, noise=None):
        """
        Diffuse the data (t == 0 means diffused for 0 steps)
        """
        if noise is None:
            noise = self.get_noise(x_start.shape, x_start.device)
        
        gamma_t = self.gamma(t).view(-1, *[1] * (len(x_start.shape) - 1))
        x_start_scaled = self.scale_input(x_start)
        x_noisy = (x_start_scaled * torch.sqrt(gamma_t)) + (noise * torch.sqrt(1 - gamma_t))
        x_noisy = self.unscale_output(x_noisy)
        return x_noisy

    def p_sample(self, x_noisy, x_start_pred, t, t_next):
        gamma_t = self.gamma(t).view(-1, *[1] * (len(x_noisy.shape) - 1))
        gamma_t_next = self.gamma(t_next).view(-1, *[1] * (len(x_noisy.shape) - 1))
        sigma = self.sample_eta * ((1 - gamma_t / gamma_t_next) * (1 - gamma_t_next) / (1 - gamma_t)).sqrt()
        c = (1 - gamma_t_next - sigma ** 2).sqrt()

        x_start_pred_scaled = self.scale_input(x_start_pred)
        x_noisy_scaled = self.scale_input(x_noisy)

        noise_pred = torch.rsqrt(1 - gamma_t) * (x_noisy_scaled - torch.sqrt(gamma_t) * x_start_pred_scaled)
        x_noisy_next = (x_start_pred_scaled * gamma_t_next.sqrt()) + (c * noise_pred) + (sigma * self.get_noise(x_noisy.shape, x_noisy.device))
        x_noisy_next = self.unscale_output(x_noisy_next)
        return x_noisy_next
    
    def scale_input(self, x):
        return ((x * 2.0) - 1.0) * self.snr_scale

    def unscale_output(self, x):
        x = ((x / self.snr_scale) + 1) / 2
        return torch.clamp(x, 0., 1.)
    
    def get_noise(self, shape, device):
        return torch.randn(shape, device=device)

    def compute_loss(self, preds, targets, num_gts):
        targets_scaled = self.scale_input(targets)
        preds_scaled = self.scale_input(preds)
        mse_loss = F.mse_loss(preds_scaled, targets_scaled, reduction='none')
        mse_loss = mse_loss.mean(-1).sum() / num_gts
        return {'loss_mse': mse_loss}