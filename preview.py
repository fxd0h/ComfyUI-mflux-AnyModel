"""Live preview + progress bar for the mflux sampler, bridged into ComfyUI.

mflux denoises inside its own loop and only returns the final image. ComfyUI, meanwhile, has a
first-class channel for streaming previews and driving the node's progress bar: comfy.utils.ProgressBar.
This module joins the two. It registers a duck-typed callback on the model instance's CallbackRegistry
(mflux calls call_before_loop / call_in_loop each step), decodes the running latents to a small PIL
image with mflux's own VAE, and pushes it through ProgressBar.update_absolute(step, total, preview).

The decode is the same recipe mflux's StepwiseHandler uses (unpack_latents -> vae decode -> denormalize),
so the preview is faithful, not a cheap approximation. A per-step VAE decode is not free, so previews
are strided (default: every other step, always the last). Registering the callback also makes ComfyUI's
Cancel button work mid-generation: update_absolute raises the interrupt exception the executor watches.
"""
import importlib

# family (as the loader labels it) -> the LatentCreator that unpacks that family's latents.
# Matched by prefix, longest first, so "krea2-depth" resolves before a bare "krea2" rule would.
_LATENT_CREATORS = {
    "krea2": ("mflux.models.krea2.latent_creator.krea2_latent_creator", "Krea2LatentCreator"),
    "ideogram4": ("mflux.models.ideogram4.latent_creator.ideogram4_latent_creator", "Ideogram4LatentCreator"),
    "flux2": ("mflux.models.flux2.latent_creator.flux2_latent_creator", "Flux2LatentCreator"),
    "flux3": ("mflux.models.flux3.latent_creator.flux3_latent_creator", "Flux3LatentCreator"),
    "qwen": ("mflux.models.qwen.latent_creator.qwen_latent_creator", "QwenLatentCreator"),
    # Qwen-Image-2.1 has its own VAE and packing; the longer prefix wins over "qwen".
    "qwen21": ("mflux.models.qwen21.latent_creator.qwen_image21_latent_creator", "QwenImage21LatentCreator"),
    "ming": ("mflux.models.ming_image.latent_creator.ming_latent_creator", "MingLatentCreator"),
    # lens has no LatentCreator in mflux; it falls through to progress-bar-only.
    "z-image": ("mflux.models.z_image.latent_creator.z_image_latent_creator", "ZImageLatentCreator"),
    "fibo": ("mflux.models.fibo.latent_creator.fibo_latent_creator", "FiboLatentCreator"),
    "ernie": ("mflux.models.ernie_image.latent_creator.ernie_latent_creator", "ErnieLatentCreator"),
    "mage-flow": ("mflux.models.mage_flow.latent_creator.mage_flow_latent_creator", "MageFlowLatentCreator"),
    # boogu has no LatentCreator in mflux yet; it falls through to progress-bar-only.
    "flux": ("mflux.models.flux.latent_creator.flux_latent_creator", "FluxLatentCreator"),
}

# model class name -> LatentCreator, checked before the family table. Qwen-Image-2.1 shares the
# "qwen"/"qwen-edit" family labels with 1.x but packs 64-channel latents, and its txt2img and edit
# variants each unpack with their own creator.
_CLASS_LATENT_CREATORS = {
    "QwenImage21": ("mflux.models.qwen21.latent_creator.qwen21_latent_creator", "Qwen21LatentCreator"),
    "QwenImage21Edit": ("mflux.models.qwen21.latent_creator.qwen_image21_latent_creator", "QwenImage21LatentCreator"),
    "QwenImage21Controlnet": ("mflux.models.qwen21.latent_creator.qwen_image21_latent_creator", "QwenImage21LatentCreator"),
}


# Classes whose denoise loop is a plain Euler step, x_{t+1} = x_t + (s_{t+1} - s_t) * v, but that do
# not hand `denoised` to callbacks. Their raw mid-run latents decode to mostly noise (on a 6-step turbo
# schedule, every preview but the last), so ComfyLivePreview shows the model's x0 estimate instead.
_X0_ESTIMATE_CLASSES = {"QwenImage21", "QwenImage21Edit", "QwenImage21Controlnet"}


def _import_creator(module, cls):
    try:
        return getattr(importlib.import_module(module), cls)
    except Exception:
        return None


def resolve_latent_creator(family, instance=None):
    """Return the LatentCreator class for a family, or None if it cannot be imported.

    None is a valid answer: the sampler degrades to a progress bar with no image preview rather
    than failing. Prefix match so every flux variant (canny/depth/fill/redux/kontext) and Krea 2's
    depth control map to their base family's creator. When the loaded model instance is given, a
    class-specific creator (see _CLASS_LATENT_CREATORS) takes precedence over the family's.
    """
    if instance is not None and type(instance).__name__ in _CLASS_LATENT_CREATORS:
        return _import_creator(*_CLASS_LATENT_CREATORS[type(instance).__name__])
    fam = (family or "").lower()
    for prefix, (module, cls) in sorted(_LATENT_CREATORS.items(), key=lambda kv: -len(kv[0])):
        if fam.startswith(prefix):
            return _import_creator(module, cls)
    return None


class ComfyLivePreview:
    """A duck-typed mflux callback that streams decoded steps to ComfyUI's ProgressBar."""

    def __init__(self, model, latent_creator, node_id=None, stride=2, max_size=512):
        self.model = model
        self.latent_creator = latent_creator
        self.node_id = node_id
        self.stride = max(1, int(stride))
        self.max_size = int(max_size)
        self.pbar = None
        self.total = None
        self.estimate_x0 = type(model).__name__ in _X0_ESTIMATE_CLASSES
        self._prev_latents = None

    # **kwargs: mflux adds arguments to its callback protocol over time (0.22 passes control_images),
    # and a preview must never be the reason a generation fails.
    def call_before_loop(self, seed, prompt, latents, config, canny_image=None, depth_image=None, **kwargs):
        import comfy.utils
        self.total = int(config.num_inference_steps)
        self.pbar = comfy.utils.ProgressBar(self.total, node_id=self.node_id)
        self._prev_latents = latents

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps=None, **kwargs):
        if self.pbar is None:
            import comfy.utils
            self.total = int(config.num_inference_steps)
            self.pbar = comfy.utils.ProgressBar(self.total, node_id=self.node_id)
        step = int(t) + 1
        preview = None
        if self.latent_creator is not None and (step % self.stride == 0 or step >= self.total):
            target = self._x0_estimate(t, latents, config) if self.estimate_x0 else latents
            preview = self._decode(target, config)
        self._prev_latents = latents
        # even with no image, this advances the bar and lets Cancel interrupt the loop
        self.pbar.update_absolute(step, self.total, preview)

    def _x0_estimate(self, t, latents, config):
        """The model's clean-image estimate after Euler step t, from the states on either side of it.

        x_{t+1} = x_t + (s_{t+1} - s_t) * v gives v, and x0 = x_{t+1} - s_{t+1} * v. Falls back to the
        raw latents whenever the inputs are missing, so a preview can only get better, never fail.
        """
        prev = self._prev_latents
        try:
            sigmas = config.scheduler.sigmas
            s_t, s_next = float(sigmas[int(t)]), float(sigmas[int(t) + 1])
        except Exception:
            return latents
        if prev is None or s_next == s_t:
            return latents
        import mlx.core as mx
        cur = latents.astype(mx.float32)
        velocity = (cur - prev.astype(mx.float32)) / (s_next - s_t)
        return (cur - s_next * velocity).astype(latents.dtype)

    def _decode(self, latents, config):
        try:
            from mflux.utils.image_util import ImageUtil
            unpacked = self.latent_creator.unpack_latents(
                latents=latents, height=config.height, width=config.width
            )
            vae = self.model.vae
            # Do NOT pick the decode path by `hasattr(vae, "decode_packed_latents")` alone: Ideogram 4
            # uses Flux2VAE, so it always has that method. What differs is what unpack_latents left us.
            # FLUX.2 hands back patchified latents (128ch) that still need the BN denorm + unpatchify
            # decode_packed_latents does; Ideogram 4 applies its own shift/scale and unpatchifies inside
            # unpack_latents, so its latents are already VAE-ready (32ch).
            #
            # mflux-CV is not affected: its Flux2VAE.decode_packed_latents falls through to decode()
            # when the channel count does not match the BN, so Ideogram 4 previews render correctly
            # (verified end to end). This guard is for **stock mflux from PyPI**, which ships Ideogram 4
            # without that fall-through, and which this node also has to run on.
            # Same bug, fixed one layer down here: filipstrand/mflux#444 (@plz12345) and our #468.
            latent_channels = getattr(vae, "latent_channels", 32)
            packed = hasattr(vae, "decode_packed_latents") and unpacked.shape[1] > latent_channels
            decoded = vae.decode_packed_latents(unpacked) if packed else vae.decode(unpacked)
            pil = ImageUtil._numpy_to_pil(ImageUtil._to_numpy(ImageUtil._denormalize(decoded)))
            return ("JPEG", pil.convert("RGB"), self.max_size)
        except Exception as e:
            # a preview must never break generation; drop it and keep denoising
            print(f"[mflux] live preview decode skipped ({type(e).__name__}: {e})")
            return None


class _RegistryGuard:
    """Register a preview callback on a model's CallbackRegistry, then restore it exactly.

    The model instance is cached across runs (keep_loaded), and its registry persists with it.
    Appending without cleanup would stack a new preview callback every generation. This snapshots
    the registry's lists on enter and restores them on exit, so nothing leaks between runs.
    """

    def __init__(self, instance, callback):
        self.registry = getattr(instance, "callbacks", None)
        self.callback = callback
        self.saved = None

    def __enter__(self):
        reg = self.registry
        if reg is None:
            return self
        self.saved = (list(reg.before_loop), list(reg.in_loop),
                      list(reg.after_loop), list(reg.interrupt))
        reg.register(self.callback)
        return self

    def __exit__(self, *exc):
        reg, saved = self.registry, self.saved
        if reg is not None and saved is not None:
            reg.before_loop, reg.in_loop, reg.after_loop, reg.interrupt = (
                saved[0], saved[1], saved[2], saved[3])
        return False
