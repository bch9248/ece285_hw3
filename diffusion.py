"""Denoising diffusion probabilistic model (Ho et al., 2020) with a DDIM sampler (Song et al., 2021).

Forward process:  q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I)
Training loss:    E_{t, x_0, eps} || eps - eps_theta(sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps, t) ||^2
Reverse step:     x_{t-1} = mu_tilde(x_t, x0_hat) + sigma_t z,  x0_hat from eps_theta
"""
import math

import torch
import torch.nn.functional as F


def make_betas(schedule, T):
    if schedule == "linear":                      # Ho et al. 2020
        return torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    if schedule == "cosine":                      # Nichol & Dhariwal 2021
        s = 0.008
        x = torch.linspace(0, T, T + 1, dtype=torch.float64)
        abar = torch.cos((x / T + s) / (1 + s) * math.pi / 2) ** 2
        abar = abar / abar[0]
        return (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
    raise ValueError(f"unknown schedule {schedule}")


class GaussianDiffusion:
    def __init__(self, T=1000, schedule="linear", device="cpu"):
        self.T = T
        betas = make_betas(schedule, T)
        alphas = 1 - betas
        abar = torch.cumprod(alphas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        f = lambda x: x.float().to(device)   # buffers computed in float64, stored in float32
        self.betas = f(betas)
        self.abar = f(abar)
        self.sqrt_abar = f(abar.sqrt())
        self.sqrt_1m_abar = f((1 - abar).sqrt())
        # posterior q(x_{t-1} | x_t, x_0) = N(c0 x_0 + ct x_t, beta_tilde_t I)
        self.post_var = f(betas * (1 - abar_prev) / (1 - abar))
        self.post_c0 = f(betas * abar_prev.sqrt() / (1 - abar))
        self.post_ct = f((1 - abar_prev) * alphas.sqrt() / (1 - abar))

    @staticmethod
    def _at(v, t):
        return v[t][:, None, None, None]

    def q_sample(self, x0, t, noise):
        return self._at(self.sqrt_abar, t) * x0 + self._at(self.sqrt_1m_abar, t) * noise

    def loss(self, model, x0):
        """Simple (unweighted) epsilon-prediction loss L_simple of Ho et al."""
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t).float(), noise)

    def predict_x0(self, x_t, t, eps):
        return (x_t - self._at(self.sqrt_1m_abar, t) * eps) / self._at(self.sqrt_abar, t)

    @torch.no_grad()
    def ddpm_sample(self, model, shape, generator=None, clip=True, var="posterior", record=()):
        """Ancestral sampling over all T steps (Ho et al. Alg. 2).
        var: sigma_t^2 = 'posterior' (beta tilde) or 'beta'. record: timesteps whose x_t to return too."""
        device = self.betas.device
        x = torch.randn(shape, generator=generator, device=device)
        traj = {}
        for i in reversed(range(self.T)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            x0 = self.predict_x0(x, t, model(x, t).float())
            if clip:
                x0 = x0.clamp(-1, 1)
            x = self._at(self.post_c0, t) * x0 + self._at(self.post_ct, t) * x
            if i > 0:
                sigma2 = self.post_var[i] if var == "posterior" else self.betas[i]
                x = x + sigma2.sqrt() * torch.randn(shape, generator=generator, device=device)
            if i in record:
                traj[i] = x.clone()
        return (x, traj) if record else x

    @torch.no_grad()
    def ddim_sample(self, model, shape, steps=100, eta=0.0, generator=None, clip=True):
        """DDIM on `steps` evenly spaced timesteps (eta=0: deterministic; eta=1: DDPM-like)."""
        device = self.betas.device
        ts = torch.linspace(self.T - 1, 0, steps).round().long().tolist()
        x = torch.randn(shape, generator=generator, device=device)
        for k, i in enumerate(ts):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = model(x, t).float()
            x0 = self.predict_x0(x, t, eps)
            if clip:
                x0 = x0.clamp(-1, 1)
                eps = (x - self.sqrt_abar[i] * x0) / self.sqrt_1m_abar[i]
            if k == len(ts) - 1:
                return x0
            a_t, a_prev = self.abar[i], self.abar[ts[k + 1]]
            sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev - sigma ** 2).sqrt() * eps
            if eta > 0:
                x = x + sigma * torch.randn(shape, generator=generator, device=device)
        return x

    def sample(self, model, shape, sampler="ddim", steps=100, generator=None):
        if sampler == "ddpm":
            return self.ddpm_sample(model, shape, generator=generator)
        return self.ddim_sample(model, shape, steps=steps, generator=generator)
