"""
Self-test for Phase 1 of the flexible mflux node (dispatch + capability).

Runs against the REAL installed mflux fork, no pytest, no weight downloads:
    python selftest_phase1.py
Exits non-zero on any failure. This is the anti-drift guard — if mflux renames a
class or changes a generate_image signature, these assertions catch it.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import mflux_dispatch as D
import nodes
import capability as C
from mflux.models.flux.variants.txt2img.flux import Flux1
from mflux.models.fibo.variants.txt2img.fibo import FIBO
from mflux.models.flux.variants.controlnet.flux_controlnet import Flux1Controlnet
from mflux.models.ideogram4.variants.txt2img.ideogram4 import Ideogram4
from mflux.models.flux2.variants.edit.flux2_klein_edit import Flux2KleinEdit
from mflux.cli.defaults import defaults as ui
from mflux.models.common.config.model_config import AVAILABLE_MODELS

_checks = 0


def ok(cond, msg):
    global _checks
    _checks += 1
    if not cond:
        print(f"  FAIL: {msg}")
        raise AssertionError(msg)


# ---- 1. dispatch: no variant alias silently degrades to a base txt2img class ----
_BASE_TXT2IMG = {Flux1, FIBO}  # the classes a flux-/fibo- variant would wrongly fall back to
_VARIANT_FAMILY_PREFIXES = ("flux-", "fibo-", "krea2-", "z-image-controlnet")
for alias in D.ALIAS_DISPATCH:
    cls, family = D.pick_model_class(alias)
    ok(cls not in _BASE_TXT2IMG, f"{alias} degraded to a base txt2img class (trap reintroduced)")
    ok(family.startswith(_VARIANT_FAMILY_PREFIXES), f"{alias} family={family} unexpected")
print("1. variant aliases dispatch to dedicated classes (no txt2img degradation) OK")

# ---- 2. every dropdown-eligible alias resolves to a config + class ----
dropdown = [m for m in (list(nodes.MODEL_CHOICES) + list(AVAILABLE_MODELS))
            if m not in D.SEEDVR2_ALIASES]
for alias in dropdown:
    cls, family, cfg, path = D.resolve_config_and_path(alias)
    ok(cls is not None and cfg is not None, f"{alias} did not resolve")
    # dev-redux is the exception: its HF repo is adapter-only, so it resolves to the FLUX.1-dev
    # base path rather than None (mflux loads the redux adapter separately).
    if family == "flux-redux":
        ok(path == "black-forest-labs/FLUX.1-dev", f"redux base path, got {path!r}")
    else:
        ok(path is None, f"builtin {alias} should resolve to path None, got {path!r}")
    ok(D.is_builtin_name(alias) or alias == "ideogram4", f"{alias} not detected builtin")
print(f"2. all {len(dropdown)} builtin aliases resolve (class+config, path as expected) OK")

# ---- 3. constructor-kwarg adaptation (pure, no weight load) ----
kw_ideo = D.build_kwargs(Ideogram4, quantize=8, bake_lora=True, lora_paths=["x"], lora_scales=[1.0])
import inspect as _insp
_ideo_takes_bake = "bake_lora" in _insp.signature(Ideogram4.__init__).parameters
ok(("bake_lora" in kw_ideo) == _ideo_takes_bake, "bake_lora forwarded to Ideogram4 exactly when its signature takes it")
ok("lora_paths" in kw_ideo and "model_config" in kw_ideo, "Ideogram4 must accept lora + config")
kw_cn = D.build_kwargs(Flux1Controlnet, controlnet_path="cn", bake_lora=True)
ok("controlnet_path" in kw_cn, "Flux1Controlnet must receive controlnet_path")
ok("bake_lora" in kw_cn, "Flux1Controlnet must receive bake_lora")
kw_flux = D.build_kwargs(Flux1)
ok("controlnet_path" not in kw_flux, "Flux1 must NOT receive controlnet_path")
print("3. build_kwargs adapts to each constructor (ideo no bake_lora, cn has controlnet_path) OK")

# ---- 3b. krea2-depth controlnet wiring ----
if D.Krea2Depth is not None:
    from mflux.models.krea2.variants.controlnet.krea2_depth import Krea2Depth
    from mflux.models.krea2.variants.txt2img.krea2 import Krea2
    cls_kd, fam_kd = D.pick_model_class("krea-2-depth")
    ok(cls_kd is Krea2Depth and fam_kd == "krea2-depth", "krea-2-depth must dispatch to Krea2Depth")
    ok(D.pick_model_class("krea2-depth")[0] is Krea2Depth, "krea2-depth spelling alias must dispatch to Krea2Depth")
    ok(D.pick_model_class("krea-2")[0] is Krea2, "plain krea-2 must STILL be txt2img Krea2, not depth")
    ok(D.requires_controlnet_path(Krea2Depth), "Krea2Depth must require controlnet_path")
    ok(not D.requires_controlnet_path(Flux1Controlnet), "Flux1Controlnet controlnet_path is optional")
    _, _, cfg_kd, path_kd = D.resolve_config_and_path("krea-2-depth")
    ok(cfg_kd is not None and path_kd is None, "krea-2-depth resolves to the krea2 config, path None")
    kw_kd = D.build_kwargs(Krea2Depth, controlnet_path="ckpt", controlnet_strength=0.8, bake_lora=True)
    ok(kw_kd.get("controlnet_path") == "ckpt", "Krea2Depth must receive controlnet_path")
    ok(kw_kd.get("controlnet_strength") == 0.8, "Krea2Depth must receive controlnet_strength (constructor arg)")
    ok("bake_lora" not in kw_kd, "Krea2Depth has no bake_lora arg")
    ok("krea2-depth" in D.WIRED_VARIANT_FAMILIES, "krea2-depth must be a wired variant family")
    ok("krea2-depth" in D.NEEDS_ANY_IMAGE, "krea2-depth must be flagged as needing an image source")
    print("3b. krea2-depth wiring (controlnet_path required, krea2 config, strength passthrough) OK")
else:
    ok(D.pick_model_class("krea-2")[0].__name__ == "Krea2", "plain krea-2 still txt2img on upstream")
    print("3b. krea2-depth wiring skipped: runtime without Krea2Depth (upstream mflux)")

# ---- 3d. families added upstream after 0.18 must not fall into an older ladder rung ----
_routes = [
    ("qwen-image-2.1", "QwenImage21", "qwen21"), ("qwen-2.1", "QwenImage21", "qwen21"),
    ("qwen-image-21", "QwenImage21", "qwen21"), ("qwen-image-2.1-turbo", "QwenImage21", "qwen21"),
    ("qwen-image-2.1-edit", "QwenImage21Edit", "qwen21-edit"),
    ("qwen-image-2.1-controlnet-union", "QwenImage21Controlnet", "qwen21-controlnet"),
    ("ming-image-design", "MingImage", "ming"), ("lens-turbo", "LensImage", "lens"),
    ("z-image-turbo-controlnet-union-2.1", "ZImageTurboControlnet", "z-image-controlnet"),
    ("krea-2-controlnet-depth", "Krea2Controlnet", "krea2-depth"),
]
for alias, cls_name, fam in _routes:
    if getattr(D, cls_name) is None:
        continue
    cls, got = D.pick_model_class(alias)
    ok(cls.__name__ == cls_name and got == fam, f"{alias} must dispatch to {cls_name}/{fam}, got {cls.__name__}/{got}")
# the old Qwen-Image releases keep their classes
ok(D.pick_model_class("qwen-image")[1] == "qwen", "qwen-image (2512) stays on QwenImage")
ok(D.pick_model_class("qwen-image-edit-2511")[1] == "qwen-edit", "Edit-2511 stays on QwenImageEdit")
ok(D.pick_model_class("qwen-image-edit-2509")[1] == "qwen-edit", "Edit-2509 stays on QwenImageEdit")
if D.QwenImage21 is not None:
    ok(D.pick_model_class("/local/ckpt", "qwen-image-2.1")[1] == "qwen21", "a local 2.1 checkpoint routes by base_model")
if D.QwenImage21Edit is not None:
    _, _, cfg_e, path_e = D.resolve_config_and_path("qwen-image-2.1-edit")
    ok(cfg_e.model_name == "Qwen/Qwen-Image-2.1" and path_e is None, "2.1 edit runs on the Qwen-Image-2.1 config")
if D.Krea2Controlnet is not None and D.Krea2Depth is None:
    ok(D.pick_model_class("krea-2-depth")[0] is D.Krea2Controlnet, "saved workflows' krea-2-depth reaches upstream's ControlNet")
    ok(not D.requires_controlnet_path(D.Krea2Controlnet), "upstream ControlNet downloads its checkpoint by default")
# FLUX 3 Image Klein is also a "klein": it must not fall into the FLUX.2 rule, which matches any "klein".
if D.Flux3Klein is not None:
    for alias in ("flux3", "flux3-klein", "flux3-image-klein", "black-forest-labs/flux-3-image-klein"):
        cls3, fam3 = D.pick_model_class(alias)
        ok(cls3 is D.Flux3Klein and fam3 == "flux3", f"{alias} must dispatch to Flux3Klein, got {cls3.__name__}/{fam3}")
    _, _, cfg_b, _ = D.resolve_config_and_path("flux3-klein-base")
    ok(cfg_b.supports_guidance, "flux3-klein-base resolves to the Base config (guidance)")
    ok(D.pick_model_class("/local/ckpt", "flux3-klein-base")[1] == "flux3", "a local FLUX 3 checkpoint routes by base_model")
    ok(D.pick_model_class("flux2-klein-4b")[1] == "flux2", "FLUX.2 Klein stays on Flux2Klein")
if D.Flux3KleinEdit is not None:
    for alias, base in (("flux3-klein-edit", False), ("flux3-klein-base-edit", True)):
        cls_e, fam_e, cfg_e, path_e = D.resolve_config_and_path(alias)
        ok(cls_e is D.Flux3KleinEdit and fam_e == "flux3-edit" and path_e is None,
           f"{alias} must dispatch to Flux3KleinEdit on a builtin config")
        ok(bool(cfg_e.supports_guidance) is base, f"{alias} runs on the {'Base' if base else 'distilled'} config")
    ok("flux3-klein-edit" in D.DROPDOWN_EXTRA, "the FLUX 3 edit is offered in the dropdown")

# mflux 0.24 / 0.25 families: each has its own class, none may fall through to Flux1 or an older sibling.
_NEW = [
    ("Anima", ("anima", "anima-turbo", "anima-base", "anima-aesthetic"), "anima"),
    ("MOSSImage", ("moss-image", "moss", "moss-image-base"), "moss"),
    ("Iris", ("iris", "iris-3b", "iris-3b-base"), "iris"),
    ("SenseNova", ("sensenova", "sensenova-u1.5-8b-mot"), "sensenova"),
    ("DreamLite", ("dreamlite", "dreamlite-mobile"), "dreamlite"),
    ("DreamLiteEdit", ("dreamlite-edit", "dreamlite-mobile-edit"), "dreamlite-edit"),
    ("Fibo2", ("fibo2", "fibo-2.0-dev", "fibo-2-0-dev"), "fibo2"),
    ("Fibo2Edit", ("fibo2-edit", "fibo2-edit-turbo", "fibo-2.0-edit-turbo"), "fibo2-edit"),
    ("Ideogram46", ("ideogram-4.6", "ideogram4.6-dev", "ideogram-4.6-dev"), "ideogram46"),
    ("Ideogram46Edit", ("ideogram-4.6-edit",), "ideogram46-edit"),
]
for cls_name, aliases, fam in _NEW:
    want = getattr(D, cls_name)
    if want is None:
        continue
    for alias in aliases:
        got, got_fam = D.pick_model_class(alias)
        ok(got is want and got_fam == fam, f"{alias} must dispatch to {cls_name}/{fam}, got {got.__name__}/{got_fam}")
for old, cls_name in (("fibo", "FIBO"), ("fibo-edit", "FIBOEdit"), ("ideogram-4-fp8", "Ideogram4"), ("ideogram", "Ideogram4")):
    ok(D.pick_model_class(old)[0] is getattr(D, cls_name), f"{old} must stay on {cls_name}")
if D.QwenImage21 is not None:
    for alias in ("qwen-image-2-1", "qwen-image-2-1-turbo"):
        ok(D.pick_model_class(alias)[0] is D.QwenImage21, f"{alias} (dashed 2-1) must dispatch to QwenImage21")
    ok(D.pick_model_class("qwen-image-edit-2511")[0] is not D.QwenImage21, "edit-2511 is not Qwen-Image 2.1")
if D.Fibo2Edit is not None:
    ok(D.resolve_config_and_path("fibo2-edit")[2].model_name == "briaai/Fibo-2.0-dev", "fibo2-edit runs on the dev config")
    ok(D.resolve_config_and_path("fibo2-edit-turbo")[2].model_name == "briaai/Fibo-2.0-edit-turbo", "fibo2-edit-turbo on its own")
if D.DreamLiteEdit is not None:
    ok(D.resolve_config_and_path("dreamlite-mobile-edit")[2].model_name.endswith("DreamLite-mobile"), "mobile edit on the mobile config")
if D.SenseNova is not None:
    ok(not C.build_profile(D.SenseNova, "sensenova").supports_negative, "SenseNova raises on a negative prompt; never forward one")
print("3d. upstream families (Qwen 2.1, Ming, Lens, FLUX 3, Z-Image/Krea 2 ControlNets) dispatch to their own classes OK")

# ---- 3c. dev-redux base resolution (adapter-only repo needs the FLUX.1-dev base) ----
_, fam_rdx, _, path_rdx = D.resolve_config_and_path("dev-redux")
ok(fam_rdx == "flux-redux", "dev-redux family")
ok(path_rdx == "black-forest-labs/FLUX.1-dev", f"dev-redux base must default to FLUX.1-dev, got {path_rdx!r}")
# an explicit model_path still wins (bring-your-own base)
_, _, _, path_rdx2 = D.resolve_config_and_path("dev-redux", model_path="/my/local/flux")
ok(path_rdx2 == "/my/local/flux", "explicit model_path overrides the default redux base")
print("3c. dev-redux base defaults to FLUX.1-dev (adapter-only repo) OK")

# ---- 3e. the loader exposes bake_lora and forwards it (default on, the previous fixed behavior) ----
opt_loader = nodes.MfluxModelLoader.INPUT_TYPES()["optional"]
ok(opt_loader.get("bake_lora", (None, {}))[1].get("default") is True, "loader must expose bake_lora, default True")
_built = []
_real_build_model = D.build_model
D.build_model = lambda cls, **kw: _built.append(kw) or object()
try:
    for bake in (True, False):
        handle, = nodes.MfluxModelLoader().load("schnell", "none", keep_loaded=False,
                                                free_comfy_first=False, bake_lora=bake)
        ok(_built[-1]["bake_lora"] is bake, f"bake_lora={bake} must reach build_model")
    ok(handle.cache_key[-1] is False, "bake_lora must be part of the cache key")
finally:
    D.build_model = _real_build_model
print("3e. loader forwards bake_lora (default True) and keys the cache on it OK")

# ---- 4. capability profiles (introspection + small tables) ----
def prof(alias_or_cls, family=None):
    if isinstance(alias_or_cls, str):
        cls, fam = D.pick_model_class(alias_or_cls)
        return C.build_profile(cls, fam)
    return C.build_profile(alias_or_cls, family)

p_ideo = prof("ideogram4")
ok(p_ideo.is_preset_only, "ideogram4 must be preset_only")
ok(p_ideo.presets, "ideogram4 must list presets")
ok(not p_ideo.image_role_args, "ideogram4 takes no image input")
ok(not p_ideo.supports_negative, "ideogram4 has no negative_prompt")

p_flux = prof("dev")
ok(p_flux.supports_negative is False, "flux negative_prompt is inert -> supports_negative False")
ok(p_flux.supports_img2img, "flux supports img2img")

p_qwen = prof("qwen")
ok(p_qwen.supports_negative is True, "qwen negative_prompt is effective")

p_z = prof("z-image-turbo")
_z_extras = {"shift", "sigma_schedule", "mcf_max_change"} & p_z.gen_kwargs
ok(_z_extras == ({"shift", "sigma_schedule", "mcf_max_change"} if _z_extras else set()),
   "z-image #353 kwargs: all present (cv runtime) or none (upstream)")

p_fill = prof("dev-fill")
ok("masked_image_path" in p_fill.required_image_args, "fill must require masked_image_path")
ok("image_path" in p_fill.required_image_args, "fill must require image_path")

p_redux = prof("dev-redux")
ok("redux_image_paths" in p_redux.required_image_args, "redux must require redux_image_paths")

p_cn = prof("dev-controlnet-canny")
ok("controlnet_image_path" in p_cn.required_image_args, "controlnet must require controlnet_image_path")

p_edit = prof("qwen-image-edit")
ok("image_paths" in p_edit.required_image_args, "qwen-edit must require image_paths")

p_f2e = prof(Flux2KleinEdit, "flux2-edit")
ok("guidance" in p_f2e.gen_kwargs, "flux2-edit should expose guidance (PR #421 in 0.18.0)")
print("4. capability profiles correct (preset-only, negative inert/effective, image roles) OK")

print(f"\nALL PHASE-1 SELF-TESTS PASSED ({_checks} checks)")
