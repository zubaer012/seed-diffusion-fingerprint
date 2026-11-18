"""Check that my DDIM loop (common.ddim_sample) gives the same result as diffusers' DDIMScheduler
(v0.41.0) for both eta = 0 and eta = 1, given the same noise. Exits non-zero on mismatch.

python scripts/test_ddim.py
"""
import torch
from diffusers import DDIMScheduler

from common import ddim_sample


class FakeEps(torch.nn.Module):
    """A deterministic stand-in for the UNet (elementwise ops only, so autocast cannot change it)."""

    class Out:
        def __init__(self, s):
            self.sample = s

    def forward(self, x, t):
        c = (t.float() / 1000.0)[:, None, None, None]
        return self.Out(torch.tanh(1.5 * x) * (0.3 + 0.7 * c) + 0.1 * torch.sin(3 * x))


torch.manual_seed(0)
dev = "cuda"
model = FakeEps()
x_T = torch.randn(64, 3, 32, 32, device=dev)
steps = 100
noises = [torch.randn(64, 3, 32, 32, device=dev) for _ in range(steps)]
worst = 0.0
for eta in (0.0, 1.0):
    mine = ddim_sample(model, x_T, eta, lambda k: noises[k], n_steps=steps, autocast=False)
    sch = DDIMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02, beta_schedule="linear",
                        clip_sample=True, set_alpha_to_one=True, steps_offset=0, timestep_spacing="leading",
                        prediction_type="epsilon")
    sch.set_timesteps(steps)
    x = x_T.clone()
    step_err = 0.0
    for k, t in enumerate(sch.timesteps):
        eps = model(x, t.repeat(x.shape[0]).to(dev)).sample
        # one step of my sampler from the SAME x, to separate per-step agreement from round-off growth
        one = ddim_sample(lambda xx, tt: FakeEps.Out(eps), x, eta, lambda _k: noises[k], n_steps=steps,
                          autocast=False, start_index=k, num_run=1)
        x = sch.step(eps, t, x, eta=eta, variance_noise=noises[k] if eta > 0 else None).prev_sample
        step_err = max(step_err, (one - x).abs().max().item())
    err = (mine - x).abs().max().item()
    worst = max(worst, step_err)
    print(f"eta={eta}: timesteps {sch.timesteps[0].item()}..{sch.timesteps[-1].item()}, "
          f"worst single-step |mine - diffusers| = {step_err:.2e}, after all {steps} steps = {err:.2e}")
    assert err < 1e-3, f"DDIM trajectories diverge: {err}"
# float32 round-off (~1e-7 per step) is amplified over 100 deterministic steps; per step they agree.
assert worst < 1e-5, f"DDIM step mismatch {worst}"
print("DDIM test passed")
