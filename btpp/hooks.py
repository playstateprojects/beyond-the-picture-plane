"""Forward hooks that capture FLUX image-token activations at chosen steps.

FLUX's transformer has 19 double-stream blocks (`transformer_blocks`, separate
text and image streams) and 38 single-stream blocks (`single_transformer_blocks`).
Depending on the diffusers version, a block returns either a tuple of separate
text/image tensors or one concatenated [text, image] sequence. We identify the
image tokens by sequence length, so both layouts work.

Image tokens are 2x2 patches of the VAE latent in row-major order, so at
512x512 there are 32x32 = 1024 tokens and token k sits at (k // 32, k % 32).
"""
import torch


class ActivationCapture:
    def __init__(self, transformer, double_ids, single_ids, n_img, n_txt,
                 capture_steps, proj_dim=512, proj_seed=0):
        if n_img == n_txt:
            raise ValueError("n_img == n_txt: can't tell streams apart; change --max-seq")
        self.n_img, self.n_txt = n_img, n_txt
        self.capture_steps = set(capture_steps)
        self.proj_dim, self.proj_seed = proj_dim, proj_seed
        self.proj = None
        self.step = 0
        self.buf: dict[str, torch.Tensor] = {}
        self.handles = []
        for i in double_ids:
            self.handles.append(transformer.transformer_blocks[i]
                                .register_forward_hook(self._hook(f"d{i:02d}")))
        for i in single_ids:
            self.handles.append(transformer.single_transformer_blocks[i]
                                .register_forward_hook(self._hook(f"s{i:02d}")))

    # called by the pipeline after each denoising step
    def on_step_end(self, pipe, i, t, kwargs):
        self.step = i + 1
        return kwargs

    def reset(self):
        self.step = 0
        self.buf = {}

    def remove(self):
        for h in self.handles:
            h.remove()

    def _image_tokens(self, out):
        tensors = [t for t in (out if isinstance(out, (tuple, list)) else (out,))
                   if torch.is_tensor(t) and t.dim() == 3]
        for t in tensors:
            if t.shape[1] == self.n_img:
                return t
        for t in tensors:
            if t.shape[1] == self.n_img + self.n_txt:
                return t[:, -self.n_img:]   # concatenated as [text, image]
        shapes = [tuple(t.shape) for t in tensors]
        raise RuntimeError(f"no image-token tensor in block output {shapes}")

    def _projection(self, d, device):
        # Fixed random Gaussian projection (Johnson-Lindenstrauss): keeps linear
        # structure approximately while cutting storage ~6x. proj_dim=0 disables.
        if self.proj is None:
            g = torch.Generator(device="cpu").manual_seed(self.proj_seed)
            p = torch.randn(d, self.proj_dim, generator=g) / self.proj_dim ** 0.5
            self.proj = p.to(device)
        return self.proj

    def _hook(self, name):
        def hook(module, inputs, out):
            if self.step not in self.capture_steps:
                return
            x = self._image_tokens(out).float()
            if self.proj_dim:
                x = x @ self._projection(x.shape[-1], x.device)
            self.buf[f"{name}_t{self.step:02d}"] = x.to(torch.float16).cpu()
        return hook
