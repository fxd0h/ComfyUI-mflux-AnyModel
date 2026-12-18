"""
Dispatch layer for the flexible mflux ComfyUI node.

Maps a model alias / HF repo / local path to (1) the correct mflux *variant* class,
(2) a resolved ModelConfig, (3) the load path, and constructs the model adapting to
each class's real constructor.

Ground-truthed by introspecting the installed mflux fork (fxd0h/mflux @ vfx1,
base 0.18.0) on 2026-06-08 — NOT derived from save.py (which only picks base
families and would silently route every flux variant to plain Flux1 txt2img).

Verified constructor shapes:
  - most:            (quantize, model_path, lora_paths, lora_scales, bake_lora, model_config)
  - Flux1Controlnet: + controlnet_path
  - Ideogram4:       (quantize, model_path, model_config, lora_paths, lora_scales)   # no bake_lora
  - FIBO / Ernie:    (quantize, model_path, lora_paths, lora_scales, model_config)   # no bake_lora
  - SeedVR2:         (quantize, model_path, model_config)                            # no lora (own node)
"""
import importlib
import inspect
import re

from mflux.models.common.config import ModelConfig


def _imp(path, name):
    """Import name from module path, returning None if the installed mflux lacks it.

    The node is fork-agnostic: it drives whatever mflux is installed. Our fork (mflux-CV)
    ships extra families (Krea 2, Boogu, FLUX.2-Klein edit, ...) that stock upstream mflux
    does not have. A hard import of those would crash the whole node at load for every
    registry user on upstream mflux, so each model class is imported defensively and simply
    absent (None) when the installed mflux does not provide it. Dispatch and the dropdown
    skip the absent ones."""
    try:
        return getattr(importlib.import_module(path), name)
    except Exception:
        return None


Flux1 = _imp("mflux.models.flux.variants.txt2img.flux", "Flux1")
Flux1Kontext = _imp("mflux.models.flux.variants.kontext.flux_kontext", "Flux1Kontext")
Flux1Fill = _imp("mflux.models.flux.variants.fill.flux_fill", "Flux1Fill")
Flux1Depth = _imp("mflux.models.flux.variants.depth.flux_depth", "Flux1Depth")
Flux1Redux = _imp("mflux.models.flux.variants.redux.flux_redux", "Flux1Redux")
Flux1Controlnet = _imp("mflux.models.flux.variants.controlnet.flux_controlnet", "Flux1Controlnet")
Flux1InContextFill = _imp("mflux.models.flux.variants.in_context.flux_in_context_fill", "Flux1InContextFill")
Flux2Klein = _imp("mflux.models.flux2.variants.txt2img.flux2_klein", "Flux2Klein")
Flux2KleinEdit = _imp("mflux.models.flux2.variants.edit.flux2_klein_edit", "Flux2KleinEdit")
Flux3Klein = _imp("mflux.models.flux3.variants.txt2img.flux3_klein", "Flux3Klein")
Flux3KleinEdit = _imp("mflux.models.flux3.variants.edit.flux3_klein_edit", "Flux3KleinEdit")
QwenImage = _imp("mflux.models.qwen.variants.txt2img.qwen_image", "QwenImage")
QwenImageEdit = _imp("mflux.models.qwen.variants.edit.qwen_image_edit", "QwenImageEdit")
ZImage = _imp("mflux.models.z_image.variants.z_image", "ZImage")
Ideogram4 = _imp("mflux.models.ideogram4.variants.txt2img.ideogram4", "Ideogram4")
Ideogram4WeightDefinition = _imp("mflux.models.ideogram4.weights.ideogram4_weight_definition", "Ideogram4WeightDefinition")
FIBO = _imp("mflux.models.fibo.variants.txt2img.fibo", "FIBO")
FIBOEdit = _imp("mflux.models.fibo.variants.edit.fibo_edit", "FIBOEdit")
ErnieImage = _imp("mflux.models.ernie_image.variants.txt2img.ernie_image", "ErnieImage")
Krea2 = _imp("mflux.models.krea2.variants.txt2img.krea2", "Krea2")
Krea2Depth = _imp("mflux.models.krea2.variants.controlnet.krea2_depth", "Krea2Depth")
BooguImage = _imp("mflux.models.boogu.variants.txt2img.boogu_image", "BooguImage")
Krea2Controlnet = _imp("mflux.models.krea2.variants.controlnet.krea2_controlnet", "Krea2Controlnet")
QwenImage21 = _imp("mflux.models.qwen21.variants.txt2img.qwen_image_21", "QwenImage21")
QwenImage21Edit = _imp("mflux.models.qwen21.variants.edit.qwen_image_21_edit", "QwenImage21Edit")
QwenImage21Controlnet = _imp("mflux.models.qwen21.variants.controlnet.qwen_image_21_controlnet", "QwenImage21Controlnet")
MingImage = _imp("mflux.models.ming_image.variants.ming_image", "MingImage")
LensImage = _imp("mflux.models.lens.variants.txt2img.lens_image", "LensImage")
MageFlow = _imp("mflux.models.mage_flow.variants.txt2img.mage_flow", "MageFlow")
MageFlowEdit = _imp("mflux.models.mage_flow.variants.edit.mage_flow_edit", "MageFlowEdit")
# Added with mflux 0.24 / 0.25.
Anima = _imp("mflux.models.anima.variants.txt2img.anima", "Anima")
MOSSImage = _imp("mflux.models.moss_image.variants", "MOSSImage")
Iris = _imp("mflux.models.iris.variants", "Iris")
SenseNova = _imp("mflux.models.sensenova.variants", "SenseNova")
DreamLite = _imp("mflux.models.dreamlite.variants.txt2img.dreamlite", "DreamLite")
DreamLiteEdit = _imp("mflux.models.dreamlite.variants.edit.dreamlite_edit", "DreamLiteEdit")
Fibo2 = _imp("mflux.models.fibo2.variants.txt2img.fibo2", "Fibo2")
Fibo2Edit = _imp("mflux.models.fibo2.variants", "Fibo2Edit")
Ideogram46 = _imp("mflux.models.ideogram4_6.variants.txt2img.ideogram4_6", "Ideogram46")
Ideogram46Edit = _imp("mflux.models.ideogram4_6.variants.edit.ideogram4_6_edit", "Ideogram46Edit")
# Z-Image Union ControlNet. Its generate_image takes `controls: list[ControlSpec]` rather than an
# image path, so the role is special-cased (see inject_image in nodes.py). ControlType/ControlSpec
# are imported here so the sampler can build the specs without importing mflux internals itself.
# Note its return annotation says `-> Image.Image` but it actually hands back a GeneratedImage;
# the sampler reads `.image` when present instead of trusting either.
ZImageTurboControlnet = _imp("mflux.models.z_image.variants.controlnet.z_image_turbo_controlnet", "ZImageTurboControlnet")
ControlSpec = _imp("mflux.models.z_image.variants.controlnet.control_types", "ControlSpec")
ControlType = _imp("mflux.models.z_image.variants.controlnet.control_types", "ControlType")


def _materialize_import_time_lazy_arrays():
    """Unbind mflux's module-level lazy MLX arrays from the thread that imported us.

    MLX >= 0.31 keeps a Metal command encoder per *thread* and pins an unevaluated array to the
    stream of the thread that recorded it; evaluating it anywhere else raises
    "There is no Stream(gpu, N) in current thread" (ml-explore/mlx#3529, still open on 0.32).

    ComfyUI imports custom nodes on the main thread but runs every node on its single prompt_worker
    thread, so any lazy array created at import time is born on the wrong thread. QwenVAE declares

        LATENTS_MEAN = mx.array([...]).reshape(1, 16, 1, 1, 1)

    and that trailing reshape records a primitive instead of materializing, so the constant stays
    lazy. The first eval downstream of a QwenVAE encode/decode then dies. That is exactly why
    `qwen-image-edit` and `krea-2-depth` failed inside ComfyUI while every other family worked:
    Krea 2 reuses the Qwen VAE (krea2_initializer sets `model.vae = QwenVAE()`).

    Evaluating the constants here, on the importing thread, materializes them so they carry no
    stream affinity and can be used from any thread.
    """
    try:
        import mlx.core as mx
        from mflux.models.qwen.model.qwen_vae.qwen_vae import QwenVAE
    except Exception:
        return  # stock mflux without the Qwen VAE, or MLX missing: nothing to unbind
    consts = [getattr(QwenVAE, name, None) for name in ("LATENTS_MEAN", "LATENTS_STD")]
    consts = [c for c in consts if isinstance(c, mx.array)]
    if consts:
        try:
            mx.eval(*consts)
        except Exception:
            pass  # never block node import over this


_materialize_import_time_lazy_arrays()

# Variant aliases that must dispatch to a dedicated class (a plain base-family
# ladder would route all of these to Flux1 and silently ignore their image inputs).
# Each entry verified against the CLI entrypoint that instantiates that class.
_ALIAS_DISPATCH_RAW = {
    "dev-kontext":              (Flux1Kontext,       "flux-kontext"),    # flux_generate_kontext.py
    "dev-fill":                 (Flux1Fill,          "flux-fill"),       # flux_generate_fill.py
    "dev-fill-catvton":         (Flux1InContextFill, "flux-catvton"),    # flux_generate_in_context_catvton.py
    "dev-depth":                (Flux1Depth,         "flux-depth"),      # flux_generate_depth.py
    "dev-redux":                (Flux1Redux,         "flux-redux"),      # flux_generate_redux.py
    "dev-controlnet-canny":     (Flux1Controlnet,    "flux-controlnet"), # flux_generate_controlnet.py
    "schnell-controlnet-canny": (Flux1Controlnet,    "flux-controlnet"), # flux_generate_controlnet.py
    "dev-controlnet-upscaler":  (Flux1Controlnet,    "flux-upscaler"),   # flux_upscale.py (is controlnet)
    "fibo-edit":                (FIBOEdit,           "fibo-edit"),       # fibo_edit.py (not txt2img FIBO)
    "fibo-edit-rmbg":           (FIBOEdit,           "fibo-edit"),       # fibo_edit.py
    # Krea 2 depth-ControlNet (krea2_depth_generate.py). Needs a controlnet_path (the depth-control
    # checkpoint) supplied on the loader; routes here only via these explicit aliases so plain
    # "krea-2" still lands on txt2img Krea2.
    # Upstream mflux ships the same depth ControlNet as Krea2Controlnet (krea2_controlnet_generate.py,
    # after 0.22.0); the fork's Krea2Depth wins when both exist, so saved workflows keep their alias.
    "krea-2-depth":             (Krea2Depth or Krea2Controlnet, "krea2-depth"),
    "krea2-depth":              (Krea2Depth or Krea2Controlnet, "krea2-depth"),
    # Z-Image Union ControlNet (z_image_turbo_generate_controlnet.py). Explicit aliases only, so a
    # plain "z-image-turbo" still lands on txt2img ZImage. One control image per MfluxImage in the
    # chain; the type of each comes from the sampler's control_type widget.
    "z-image-controlnet":       (ZImageTurboControlnet, "z-image-controlnet"),
    "z-image-turbo-controlnet": (ZImageTurboControlnet, "z-image-controlnet"),
}
# Drop entries whose class is absent from the installed mflux (upstream lacks fork-only variants).
ALIAS_DISPATCH = {k: v for k, v in _ALIAS_DISPATCH_RAW.items() if v[0] is not None}

# Aliases handled by dedicated nodes, not the txt2img/edit sampler.
SEEDVR2_ALIASES = {"seedvr2", "seedvr2-3b", "seedvr2-7b", "seedvr2-7B"}

# Aliases that resolve but have no standard generate_image sampler API (special output
# or a different entrypoint) — excluded from the sampler dropdown so they never crash it.
# Qwen-Image-Layered decomposes an image into RGBA layers (i2l), not a txt2img/edit sampler.
NON_SAMPLER_ALIASES = {"qwen-image-layered", "qwen-layered"}

# Base txt2img families the sampler drives end-to-end (seed/prompt, optional img2img).
BASE_FAMILIES = {"flux", "qwen", "qwen21", "z-image", "ideogram4", "fibo", "ernie", "flux2", "krea2", "boogu",
                 "mage-flow", "ming", "lens", "flux3", "anima", "moss", "iris", "sensenova", "dreamlite", "fibo2",
                 "ideogram46"}

# Variant/edit families the sampler drives via the typed MfluxImage feeder (primary +
# optional mask + optional depth/control map + multi-image). catvton and the in-context
# diptych variants are left out (multi-image diptych roles the feeder does not model).
# krea2-depth is wired now that the loader exposes controlnet_path (+ controlnet_strength):
# feed a room photo on 'image' (DepthPro auto-derives the depth) or a precomputed depth on 'map_image'.
WIRED_VARIANT_FAMILIES = {
    "flux-kontext", "flux-fill", "flux-depth", "flux-redux", "flux-controlnet",
    "qwen-edit", "fibo-edit", "flux2-edit", "krea2-depth",
    # Mage Flow's instruction edit takes image_paths, the same list role qwen-edit/flux2-edit use.
    "mage-flow-edit",
    # Z-Image Union ControlNet: control images arrive through the same MfluxImage chain, and are
    # turned into ControlSpecs rather than paths.
    "z-image-controlnet",
    # Qwen-Image-2.1 instruction edit (image_paths + optional mask_image) and its Union ControlNet
    # (controlnet_image_path).
    "qwen21-edit", "qwen21-controlnet",
    # FLUX 3 Image Klein edit: one to ten references on image_paths, like flux2-edit.
    "flux3-edit",
    # DreamLite edit takes one image_path; FIBO 2 and Ideogram 4.6 edits take image_paths.
    "dreamlite-edit", "fibo2-edit", "ideogram46-edit",
}
# Edit/variant aliases that are valid models but not present in ui.MODEL_CHOICES.
# (krea-2-depth / krea2-depth come from ALIAS_DISPATCH and already surface in the dropdown.)
# Only offered when the installed mflux actually provides the backing class.
DROPDOWN_EXTRA = []
if QwenImageEdit is not None:
    DROPDOWN_EXTRA.append("qwen-image-edit")
if Flux2KleinEdit is not None:
    DROPDOWN_EXTRA.append("flux2-klein-edit")
if Krea2 is not None:
    DROPDOWN_EXTRA += ["krea-2", "krea-2-raw"]
if MageFlow is not None:
    DROPDOWN_EXTRA += ["mage-flow", "mage-flow-turbo", "mage-flow-base"]
if MageFlowEdit is not None:
    DROPDOWN_EXTRA += ["mage-flow-edit", "mage-flow-edit-turbo"]
if ZImageTurboControlnet is not None:
    DROPDOWN_EXTRA.append("z-image-controlnet")
if QwenImage21Edit is not None:
    DROPDOWN_EXTRA.append("qwen-image-2.1-edit")
if Flux3KleinEdit is not None:
    DROPDOWN_EXTRA += ["flux3-klein-edit", "flux3-klein-base-edit"]
if DreamLiteEdit is not None:
    DROPDOWN_EXTRA += ["dreamlite-edit", "dreamlite-mobile-edit"]
if Ideogram46Edit is not None:
    DROPDOWN_EXTRA.append("ideogram-4.6-edit")

# Families whose image roles are all optional in generate_image but that still need at least
# one image source at run time (krea2-depth: DepthPro needs a photo, unless a depth map is given).
NEEDS_ANY_IMAGE = {"krea2-depth"}


_QWEN21 = re.compile(r"qwen.*(?:2[.-]1(?![0-9])|(?<![0-9])21(?![0-9]))")


def _is_qwen21(name: str) -> bool:
    # qwen-image-2.1, qwen-2.1-turbo, qwen-image-21, qwen-image-turbo-21; never 2512 or Edit-2511.
    return bool(_QWEN21.search(name))


_FLUX3 = re.compile(r"flux[-_.]?3(?![0-9])")


def _is_flux3(name: str) -> bool:
    # flux3, flux3-klein-base, black-forest-labs/flux-3-image-klein. FLUX 3 is also a "klein", so it
    # has to be caught before the FLUX.2 rule below, which matches any "klein".
    return bool(_FLUX3.search(name))


_IDEOGRAM46 = re.compile(r"ideogram[-_.]?4[.-]?6")


_FIBO2 = re.compile(r"fibo[-_.]?2(?![0-9])")


def _is_fibo2(name: str) -> bool:
    # fibo2, fibo-2.0-dev, fibo-2-edit-turbo, briaai/FIBO-2.0; never fibo / fibo-lite / fibo-edit.
    return bool(_FIBO2.search(name))


def _is_ideogram46(name: str) -> bool:
    # ideogram-4.6-dev, ideogram4.6, a local "Ideogram-4.6-dev" checkpoint; never ideogram-4-fp8.
    return bool(_IDEOGRAM46.search(name))


def _flux3_config_name(name: str) -> str:
    # The edit has no registry alias of its own: it runs on the distilled or Base config.
    return "flux3-image-klein-base" if "base" in name else "flux3-image-klein"


def pick_base_class(model: str, base_model: str = ""):
    """Base-family ladder. Order matters (qwen-edit before qwen, turbo via z-image).

    Each fork-only family is guarded on its class being available in the installed mflux;
    when absent, the model falls through (ultimately to Flux1) rather than routing to a None."""
    m, b = model.lower(), (base_model or "").lower()
    if ErnieImage is not None and "ernie" in m:
        return ErnieImage, "ernie"
    # Families added in mflux 0.24 / 0.25. Each has its own architecture, so each must be caught here
    # rather than fall through to Flux1 (or, for FIBO 2 and Ideogram 4.6, into their older siblings).
    if Anima is not None and ("anima" in m or "anima" in b):
        return Anima, "anima"
    if MOSSImage is not None and ("moss" in m or "moss" in b):
        return MOSSImage, "moss"
    if Iris is not None and ("iris" in m or "iris" in b):
        return Iris, "iris"
    if SenseNova is not None and ("sensenova" in m or "sensenova" in b):
        return SenseNova, "sensenova"
    if (DreamLite is not None or DreamLiteEdit is not None) and ("dreamlite" in m or "dreamlite" in b):
        if "edit" in m and DreamLiteEdit is not None:
            return DreamLiteEdit, "dreamlite-edit"
        if DreamLite is not None:
            return DreamLite, "dreamlite"
        return DreamLiteEdit, "dreamlite-edit"
    if (Fibo2 is not None or Fibo2Edit is not None) and (_is_fibo2(m) or _is_fibo2(b)):
        if "edit" in m and Fibo2Edit is not None:
            return Fibo2Edit, "fibo2-edit"
        if Fibo2 is not None:
            return Fibo2, "fibo2"
        return Fibo2Edit, "fibo2-edit"
    if (Ideogram46 is not None or Ideogram46Edit is not None) and (_is_ideogram46(m) or _is_ideogram46(b)):
        if "edit" in m and Ideogram46Edit is not None:
            return Ideogram46Edit, "ideogram46-edit"
        if Ideogram46 is not None:
            return Ideogram46, "ideogram46"
        return Ideogram46Edit, "ideogram46-edit"
    # Qwen-Image-2.1 is its own architecture, so it must not fall into the Qwen-Image ladder below.
    # A local checkpoint names it through base_model.
    if QwenImage21 is not None and (_is_qwen21(m) or _is_qwen21(b)):
        if "controlnet" in m and QwenImage21Controlnet is not None:
            return QwenImage21Controlnet, "qwen21-controlnet"
        if "edit" in m and QwenImage21Edit is not None:
            return QwenImage21Edit, "qwen21-edit"
        return QwenImage21, "qwen21"
    if MingImage is not None and ("ming" in m or "ming" in b):
        return MingImage, "ming"
    if LensImage is not None and ("lens" in m or "lens" in b):
        return LensImage, "lens"
    if (Flux3Klein is not None or Flux3KleinEdit is not None) and (_is_flux3(m) or _is_flux3(b)):
        if "edit" in m and Flux3KleinEdit is not None:
            return Flux3KleinEdit, "flux3-edit"
        if Flux3Klein is not None:
            return Flux3Klein, "flux3"
        return Flux3KleinEdit, "flux3-edit"
    # Upstream's Krea 2 depth ControlNet ("krea-2-controlnet-depth") before plain Krea 2.
    if Krea2Controlnet is not None and ("krea-2" in m or "krea2" in m) and "controlnet" in m:
        return Krea2Controlnet, "krea2-depth"
    # Z-Image Union ControlNet under its registry name ("z-image-turbo-controlnet-union-2.1").
    if ZImageTurboControlnet is not None and ("z-image" in m or "zimage" in m) and "controlnet" in m:
        return ZImageTurboControlnet, "z-image-controlnet"
    # Krea 2 (krea-2 / krea2), NOT Flux.1 Krea ("krea-dev" / "dev-krea", handled by the Flux1 fallback).
    if Krea2 is not None and ("krea-2" in m or "krea2" in m) and "dev" not in m:
        return Krea2, "krea2"
    if BooguImage is not None and "boogu" in m:
        return BooguImage, "boogu"
    # Mage Flow before the generic ladder; edit before txt2img so "mage-flow-edit-turbo" does not
    # land on the txt2img class and silently drop its reference images.
    if (MageFlow is not None or MageFlowEdit is not None) and ("mage-flow" in m or "mageflow" in m):
        if "edit" in m and MageFlowEdit is not None:
            return MageFlowEdit, "mage-flow-edit"
        if MageFlow is not None:
            return MageFlow, "mage-flow"
        return MageFlowEdit, "mage-flow-edit"
    if QwenImageEdit is not None and "qwen" in m and "edit" in m:
        return QwenImageEdit, "qwen-edit"
    if QwenImage is not None and "qwen" in m:
        return QwenImage, "qwen"
    if FIBO is not None and "fibo" in m:
        return FIBO, "fibo"
    if ZImage is not None and ("z-image" in m or "zimage" in m):   # z-image-turbo also routes to ZImage
        return ZImage, "z-image"
    if (Flux2Klein is not None or Flux2KleinEdit is not None) and ("flux2" in m or "flux.2" in m or "klein" in m):
        if "edit" in m and Flux2KleinEdit is not None:
            return Flux2KleinEdit, "flux2-edit"
        if Flux2Klein is not None:
            return Flux2Klein, "flux2"
        return Flux2KleinEdit, "flux2-edit"
    if Ideogram4 is not None and ("ideogram" in m or "ideogram" in b):
        return Ideogram4, "ideogram4"
    return Flux1, "flux"


def pick_model_class(model: str, base_model: str = ""):
    """Variant dispatch first (exact alias), then base ladder."""
    key = model.lower()
    if key in ALIAS_DISPATCH:
        return ALIAS_DISPATCH[key]
    return pick_base_class(model, base_model)


def is_builtin_name(model: str) -> bool:
    """True if ModelConfig.from_name resolves the alias without a model_path."""
    try:
        ModelConfig.from_name(model)
        return True
    except Exception:
        return False


def resolve_config_and_path(model: str, base_model: str = "", model_path: str = ""):
    """Return (cls, family, model_config, load_path) for any model spec.

    Ideogram-4 uses its own FP8 weight-definition resolver; everything else uses
    ModelConfig.from_name. Builtin alias -> path None; HF repo / local path -> path.
    """
    cls, family = pick_model_class(model, base_model)
    if Flux1Redux is not None and cls is Flux1Redux and not model_path:
        # The FLUX.1-Redux-dev repo is adapter-only (SigLIP + embedder, no base weights). mflux
        # loads the redux adapter from there automatically but needs the base FLUX transformer/vae/
        # text-encoders from model_path; without one it wrongly looks for a vae in the adapter repo.
        # Default the base to FLUX.1-dev (an explicit model_path still wins via the guard above).
        cfg = ModelConfig.from_name(model, base_model=base_model or None)
        return cls, family, cfg, "black-forest-labs/FLUX.1-dev"
    if ZImageTurboControlnet is not None and cls is ZImageTurboControlnet:
        # Same shape as krea2-depth: not a ModelConfig alias, so from_name would fail. The class
        # defaults model_config to the Union 2.1 controlnet config; an explicit model_path still wins.
        cfg = ModelConfig.z_image_turbo_controlnet_union_2_1()
        return cls, family, cfg, (model_path or None)
    if Krea2Controlnet is not None and cls is Krea2Controlnet and Krea2Depth is None:
        # Upstream registers the depth ControlNet as "krea-2-controlnet-depth"; the fork's spellings
        # ("krea-2-depth") are not aliases there, so they resolve through that name.
        cfg = ModelConfig.from_name("krea-2-controlnet-depth")
        return cls, family, cfg, (model_path or None)
    if QwenImage21Edit is not None and cls is QwenImage21Edit and not model_path:
        # Edit runs on the Qwen-Image-2.1 weights (the CLI defaults to that config). "qwen-image-2.1-edit"
        # is not a registry alias, and from_name would invent a config named after it.
        cfg = ModelConfig.from_name("qwen-image-2.1")
        return cls, family, cfg, None
    if DreamLiteEdit is not None and cls is DreamLiteEdit:
        # The edit has no registry alias: it runs on the DreamLite base or mobile config.
        cfg = ModelConfig.from_name("dreamlite-mobile" if "mobile" in model.lower() else "dreamlite")
        return cls, family, cfg, (model_path or None)
    if Ideogram46Edit is not None and cls is Ideogram46Edit:
        # Same: the edit runs on the Ideogram 4.6 dev config.
        cfg = ModelConfig.from_name("ideogram-4.6-dev")
        return cls, family, cfg, (model_path or None)
    if Fibo2Edit is not None and cls is Fibo2Edit:
        # The edit runs on the Edit Turbo config when the name says turbo, else on the dev config (the
        # CLI's default). from_name cannot decide this: it invents a config for an unknown name.
        cfg = ModelConfig.from_name("fibo2-edit-turbo" if "turbo" in model.lower() else "fibo2")
        return cls, family, cfg, (model_path or None)
    if Flux3KleinEdit is not None and cls is Flux3KleinEdit:
        # "flux3-klein-edit" is not a registry alias; the edit runs on the distilled or Base config,
        # picked by "base" in the model or base_model name. An explicit model_path still wins.
        cfg = ModelConfig.from_name(_flux3_config_name(model.lower() + " " + (base_model or "").lower()))
        return cls, family, cfg, (model_path or None)
    if cls is Krea2Depth:
        # krea2-depth is not a ModelConfig alias (from_name would fail); it always runs on the
        # base Krea 2 config, same as the CLI. The depth-control checkpoint arrives via controlnet_path.
        cfg = ModelConfig.krea2()
        path = model_path or None
        return cls, family, cfg, path
    if cls is Ideogram4:
        cfg = Ideogram4WeightDefinition.resolve_inference_config(model, base_model or "", model_path or None)
        if model_path:                       # honor an explicit path over the builtin alias
            path = model_path
        else:
            path = None if Ideogram4WeightDefinition.is_builtin_name(model) else None
    else:
        cfg = ModelConfig.from_name(model, base_model=base_model or None)
        mn = (getattr(cfg, "model_name", "") or "").lower()
        if "seedvr2" in mn:                  # upscaler, not a sampler model — guard by resolved name
            raise ValueError(
                f"'{model}' resolves to SeedVR2 ({cfg.model_name}), an upscaler handled by "
                f"the MfluxUpscale node (Phase 3) — not a txt2img/edit sampler model."
            )
        if model_path:
            path = model_path
        else:
            path = None if is_builtin_name(model) else model
    return cls, family, cfg, path


def supports_controlnet_stack(cls) -> bool:
    """True if the class can load several controlnets at once (its __init__ takes controlnet_paths).
    Flux1Controlnet sums their residuals; Krea2Depth is input-concat and takes a single checkpoint."""
    return "controlnet_paths" in inspect.signature(cls.__init__).parameters


def requires_controlnet_path(cls) -> bool:
    """True if the class's __init__ makes controlnet_path a required arg (no default).
    Krea2Depth requires it (the depth-control checkpoint); Flux1Controlnet defaults it to None."""
    p = inspect.signature(cls.__init__).parameters.get("controlnet_path")
    return p is not None and p.default is inspect.Parameter.empty


def build_kwargs(cls, *, quantize=None, model_config=None, model_path=None,
                 lora_paths=None, lora_scales=None, bake_lora=True,
                 controlnet_path=None, controlnet_paths=None, controlnet_strength=None):
    """Filter constructor kwargs to those the class's __init__ actually accepts.

    This is what makes the loader uniform across heterogeneous constructors
    (bake_lora absent on Ideogram/FIBO/Ernie, controlnet_path only on controlnet models,
    controlnet_strength a constructor arg on Krea2Depth but a generate_image arg on Flux1Controlnet).
    Pure / no side effects, so it is unit-testable without loading weights.
    """
    params = set(inspect.signature(cls.__init__).parameters)
    kw = {}
    if "quantize" in params:
        kw["quantize"] = quantize
    if "model_config" in params:
        kw["model_config"] = model_config
    if "model_path" in params:
        kw["model_path"] = model_path
    if "lora_paths" in params:
        kw["lora_paths"] = lora_paths
    if "lora_scales" in params:
        kw["lora_scales"] = lora_scales
    if "bake_lora" in params and bake_lora is not None:
        kw["bake_lora"] = bake_lora
    if "controlnet_paths" in params and controlnet_paths:
        kw["controlnet_paths"] = list(controlnet_paths)
    elif "controlnet_path" in params:
        # Single-checkpoint classes (Krea2Depth) only take the singular form.
        kw["controlnet_path"] = controlnet_path
    if "controlnet_strength" in params and controlnet_strength is not None:
        kw["controlnet_strength"] = controlnet_strength
    return kw


def build_model(cls, **kwargs):
    """Construct a model instance, passing only the kwargs its __init__ accepts."""
    return cls(**build_kwargs(cls, **kwargs))
