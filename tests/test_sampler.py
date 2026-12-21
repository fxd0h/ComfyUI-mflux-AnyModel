"""
Self-test for the flexible mflux node sampler logic (Phase 2 + Phase 3).
No pytest, no weight loads:
    python selftest_phase2.py
Drives normalize_and_validate / inject_image through the cases that matter:
the preset trap, negative inert/effective, image gating, and per-family image-role
injection (img2img, fill, depth, redux, controlnet, qwen-edit, fibo-edit).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import mflux_dispatch as D
import capability as C
from nodes import normalize_and_validate, model_choices, QUANTIZE_CHOICES, strip_mark

_checks = 0


def ok(cond, msg):
    global _checks
    _checks += 1
    if not cond:
        raise AssertionError("FAIL: " + msg)


def prof(alias):
    cls, fam = D.pick_model_class(alias)
    return C.build_profile(cls, fam)


def req(**over):
    base = dict(seed=42, prompt="x", negative_prompt="", steps=0, guidance=0.0,
                width=1024, height=1024, scheduler="auto", preset="(model default)",
                strict_caption_validation=False)
    base.update(over)
    return base


def img(primary="/tmp/p.png", mask=None, aux=None, strength=0.6):
    return {"primary": primary, "mask": mask, "aux": aux, "strength": strength}


# --- the steps/guidance trap on Ideogram (preset-only) ---
pi = prof("ideogram4")
fwd, notes = normalize_and_validate(pi, "auto", req(steps=8, guidance=5.0), None)
ok("num_inference_steps" not in fwd, "auto: steps must NOT reach a preset-only model")
ok("guidance" not in fwd, "auto: guidance must NOT reach a preset-only model")
ok(any("IGNORED" in n for n in notes), "auto: must warn that steps/guidance are ignored")
fwd, notes = normalize_and_validate(pi, "override", req(steps=8, guidance=5.0), None)
ok(fwd.get("num_inference_steps") == 8, "override: steps must be forwarded")
ok(any("degrade" in n for n in notes), "override: must warn about degradation")
fwd, _ = normalize_and_validate(pi, "auto", req(preset="V4_TURBO_12"), None)
ok(fwd.get("preset") == "V4_TURBO_12", "ideogram preset must be forwarded")
print("1. Ideogram preset trap OK")

# --- non-preset honors steps/guidance ---
pf = prof("dev")
fwd, _ = normalize_and_validate(pf, "auto", req(steps=20, guidance=3.5), None)
ok(fwd.get("num_inference_steps") == 20 and fwd.get("guidance") == 3.5, "flux honors steps/guidance")
print("2. non-preset honors steps/guidance OK")

# --- negative inert on flux / effective on qwen ---
fwd, notes = normalize_and_validate(pf, "auto", req(negative_prompt="blurry"), None)
ok("negative_prompt" not in fwd and any("negative_prompt" in n for n in notes), "flux negative dropped+noted")
fwd, _ = normalize_and_validate(prof("qwen"), "auto", req(negative_prompt="blurry"), None)
ok(fwd.get("negative_prompt") == "blurry", "qwen negative forwarded")
print("3. negative_prompt inert/effective OK")

# --- image gating ---
fwd, _ = normalize_and_validate(pf, "auto", req(), img())
ok(fwd.get("image_path") == "/tmp/p.png" and "image_strength" in fwd, "flux img2img passes")
try:
    normalize_and_validate(pi, "auto", req(), img()); ok(False, "ideogram must reject image")
except ValueError:
    ok(True, "ideogram rejects image")
try:
    normalize_and_validate(prof("dev-fill"), "auto", req(), None); ok(False, "fill must require image")
except ValueError:
    ok(True, "fill requires image")
print("4. image gating OK")

# --- scheduler auto/explicit ---
ok("scheduler" not in normalize_and_validate(pf, "auto", req(scheduler="auto"), None)[0], "auto scheduler not forwarded")
ok(normalize_and_validate(pf, "auto", req(scheduler="linear"), None)[0].get("scheduler") == "linear", "explicit scheduler forwarded")
print("5. scheduler handling OK")

# --- Phase 3: per-family image-role injection ---
# fill: primary + mask -> image_path + masked_image_path
fwd, _ = normalize_and_validate(prof("dev-fill"), "auto", req(), img(mask="/tmp/m.png"))
ok(fwd.get("image_path") == "/tmp/p.png" and fwd.get("masked_image_path") == "/tmp/m.png", "fill wires image+mask")
# fill without mask -> clear error
try:
    normalize_and_validate(prof("dev-fill"), "auto", req(), img()); ok(False, "fill needs mask")
except ValueError:
    ok(True, "fill without mask hard-blocks")
# depth: primary + map -> image_path + depth_image_path
fwd, _ = normalize_and_validate(prof("dev-depth"), "auto", req(), img(aux="/tmp/d.png"))
ok(fwd.get("depth_image_path") == "/tmp/d.png", "depth wires map -> depth_image_path")
# redux: primary -> redux_image_paths=[primary] (+ strength list)
fwd, _ = normalize_and_validate(prof("dev-redux"), "auto", req(), img())
ok(fwd.get("redux_image_paths") == ["/tmp/p.png"], "redux wires list")
ok(fwd.get("redux_image_strengths") == [0.6], "redux strength list")
# controlnet: primary -> controlnet_image_path (+ controlnet_strength)
fwd, _ = normalize_and_validate(prof("dev-controlnet-canny"), "auto", req(), img())
ok(fwd.get("controlnet_image_path") == "/tmp/p.png", "controlnet wires image")
# qwen-edit: primary -> image_paths=[primary]
fwd, _ = normalize_and_validate(prof("qwen-image-edit"), "auto", req(), img())
ok(fwd.get("image_paths") == ["/tmp/p.png"], "qwen-edit wires image_paths list")
# fibo-edit: primary -> image_path
fwd, _ = normalize_and_validate(prof("fibo-edit"), "auto", req(), img())
ok(fwd.get("image_path") == "/tmp/p.png", "fibo-edit wires image_path")
print("6. Phase-3 variant image-role injection OK")

# --- dispatch fixes from review ---
from mflux.models.fibo.variants.edit.fibo_edit import FIBOEdit
from mflux.models.fibo.variants.txt2img.fibo import FIBO
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
from mflux.models.flux.variants.txt2img.flux import Flux1
ok(D.pick_model_class("fibo-edit")[0] is FIBOEdit and D.pick_model_class("fibo")[0] is FIBO, "fibo-edit/fibo dispatch")
for a in ("klein-4b", "klein-9b-kv"):
    ok(D.pick_model_class(a)[0] is Flux2Klein, f"{a} -> Flux2Klein")
ok(D.pick_model_class("dev")[0] is Flux1, "dev -> Flux1")
for a in ("seedvr2", "seedvr2-7B"):
    try:
        D.resolve_config_and_path(a); ok(False, f"{a} must raise")
    except ValueError:
        ok(True, f"{a} guarded")
ok(D.resolve_config_and_path("ideogram4", "", "/local/x")[3] == "/local/x", "ideogram model_path honored")
print("7. dispatch fixes (fibo-edit/klein/seedvr2/ideogram path) OK")

# --- anti-drift: no variant produces a forwarded dict missing a required arg ---
for alias, (cls, fam) in D.ALIAS_DISPATCH.items():
    p = C.build_profile(cls, fam)
    try:
        fwd, _ = normalize_and_validate(p, "auto", req(), img(mask="/tmp/m.png", aux="/tmp/d.png"))
        ok(not (p.required_gen_params - set(fwd)),
           f"{alias}: forwarded missing {sorted(p.required_gen_params - set(fwd))}")
    except ValueError:
        ok(True, f"{alias} hard-blocks cleanly")
# override warning only when steps/guidance set
ok(not any("degrade" in n for n in normalize_and_validate(pi, "override", req(), None)[1]), "override 0/0 no warn")
print("8. anti-drift + override gating OK")

# --- dropdown: base + wired variants in, unwired/seedvr2 out (marks stripped) ---
mc = [strip_mark(m) for m in model_choices()]
ok("schnell" in mc and "ideogram4" in mc, "base models in dropdown")
ok("dev-fill" in mc and "dev-kontext" in mc and "qwen-image-edit" in mc, "wired variants in dropdown")
ok("dev-fill-catvton" not in mc and "dev-controlnet-upscaler" not in mc, "unwired variants excluded")
ok(not any(s in mc for s in D.SEEDVR2_ALIASES), "seedvr2 excluded")
ok("none" in QUANTIZE_CHOICES and "8" in QUANTIZE_CHOICES, "quantize choices")
# krea-2-depth reaches the fork's Krea2Depth, or upstream's Krea2Controlnet from mflux 0.23.0 on.
if D.Krea2Depth is not None or D.Krea2Controlnet is not None:
    ok("krea-2-depth" in mc, "krea2-depth (controlnet) must be in the dropdown when a depth ControlNet class exists")
else:
    ok("krea-2-depth" not in mc, "krea2-depth must degrade out of the dropdown on a runtime without the class")
print("9. dropdown (base + wired variants) OK")

# --- 10. krea2-depth image-role injection + needs-any-image gating (cv-only runtime) ---
pkd = prof("krea-2-depth") if D.Krea2Depth is not None else None
if pkd is not None:
    ok(pkd.image_role_args == {"image_path": "opt", "depth_image_path": "opt"}, "krea2-depth roles: image_path + depth_image_path, both opt")
    ok(not pkd.needs_image, "krea2-depth has no strictly-required image role")
    # a room photo alone -> image_path filled (DepthPro derives depth), no image_strength forced
    fwd, _ = normalize_and_validate(pkd, "auto", req(), img(primary="/tmp/room.png"))
    ok(fwd.get("image_path") == "/tmp/room.png", "krea2-depth: primary photo -> image_path")
    ok("image_strength" not in fwd, "krea2-depth: image_strength must NOT be forced (not in signature)")
    # a precomputed depth map on aux -> depth_image_path
    fwd, _ = normalize_and_validate(pkd, "auto", req(), img(primary="/tmp/room.png", aux="/tmp/depth.png"))
    ok(fwd.get("depth_image_path") == "/tmp/depth.png", "krea2-depth: aux map -> depth_image_path")
    # no image at all -> NEEDS_ANY_IMAGE hard-blocks
    try:
        normalize_and_validate(pkd, "auto", req(), None)
        ok(False, "krea2-depth with no image must raise")
    except ValueError:
        ok(True, "krea2-depth with no image hard-blocks cleanly")
    print("10. krea2-depth injection + needs-any-image gating OK")
else:
    print("10. krea2-depth injection skipped: runtime without Krea2Depth (upstream mflux)")

# --- 11. mask-preserve composite helpers ---
import numpy as np
import torch
from nodes import _preserve_composite, _mask_to_gray01
from PIL import Image
orig = torch.zeros(1, 8, 8, 3)                       # black original
edited = Image.new("RGB", (8, 8), (255, 255, 255))   # white edit
mask = torch.zeros(1, 8, 8, 3)                        # left half white = "keep original there"
mask[:, :, :4, :] = 1.0
# preserve (white=keep original): left half stays black (0), right half takes the white edit (1)
out = _preserve_composite(orig, edited, mask, keep_white=True, feather=0)[0].numpy()
ok(out[0, 0, 0] < 0.5, "preserve: white(masked) area kept from black original")
ok(out[0, 7, 0] > 0.5, "preserve: unmasked area took the white edit")
# inpaint (white=take edit): polarity flips
out2 = _preserve_composite(orig, edited, mask, keep_white=False, feather=0)[0].numpy()
ok(out2[0, 0, 0] > 0.5, "inpaint: white(masked) area took the edit")
ok(out2[0, 7, 0] < 0.5, "inpaint: unmasked area kept from black original")
# mask resizing + a MASK-shaped (B,H,W) tensor both work
g = _mask_to_gray01(torch.ones(1, 4, 4), 8, 8, 0)
ok(g.shape == (8, 8) and g.mean() > 0.9, "mask (B,H,W) resizes to target and stays white")
print("11. mask-preserve composite (preserve/inpaint polarity, resize, MASK shape) OK")

# --- 12. redux multi-reference per-image strength (Mood Board) ---
from nodes import MfluxImage
# chain three references with distinct strengths
(p1,) = MfluxImage().build(image=torch.zeros(1, 4, 4, 3), strength=1.0)
(p2,) = MfluxImage().build(image=torch.zeros(1, 4, 4, 3), image_in=p1, strength=0.7)
(p3,) = MfluxImage().build(image=torch.zeros(1, 4, 4, 3), image_in=p2, strength=0.3)
ok(len(p3.images) == 3, "chain accumulates all three reference images")
ok(p3.strengths == [1.0, 0.7, 0.3], f"per-image strengths align with the chain, got {p3.strengths}")
ok(abs(p3.strength - 1.0) < 1e-6, "scalar strength stays the primary's (first) value for img2img/controlnet")
# redux injection: redux_image_strengths must be the full aligned list, not a 1-element list
predux = prof("dev-redux")
paths = {"primary": "/tmp/a.png", "primaries": ["/tmp/a.png", "/tmp/b.png", "/tmp/c.png"],
         "mask": None, "aux": None, "strength": 1.0, "strengths": [1.0, 0.7, 0.3]}
fwd, _ = normalize_and_validate(predux, "auto", req(), paths)
ok(fwd.get("redux_image_paths") == ["/tmp/a.png", "/tmp/b.png", "/tmp/c.png"], "redux gets all reference paths")
ok(fwd.get("redux_image_strengths") == [1.0, 0.7, 0.3], f"redux_image_strengths is the full per-image list, got {fwd.get('redux_image_strengths')}")
ok("image_strength" not in fwd, "redux: bare image_strength (init blend) must NOT be forced")
print("12. redux multi-reference per-image strength OK")

# --- 13. multi-ControlNet stacking through the node ---
pcn = prof("dev-controlnet-canny")
# one controlnet: the scalar shape is unchanged
fwd, _ = normalize_and_validate(pcn, "auto", req(), img(primary="/tmp/c.png", strength=0.8))
ok(fwd.get("controlnet_image_path") == "/tmp/c.png", "single controlnet keeps the scalar image path")
ok(fwd.get("controlnet_strength") == 0.8, "single controlnet keeps the scalar strength")
# a stack: one control image per net, each with its own strength, in chain order
stack = {"primary": "/tmp/depth.png", "primaries": ["/tmp/depth.png", "/tmp/canny.png"],
         "mask": None, "aux": None, "strength": 0.65, "strengths": [0.65, 0.35]}
fwd, _ = normalize_and_validate(pcn, "auto", req(), stack)
ok(fwd.get("controlnet_image_path") == ["/tmp/depth.png", "/tmp/canny.png"], "stack passes one control image per net")
ok(fwd.get("controlnet_strength") == [0.65, 0.35], f"stack passes a strength per net, got {fwd.get('controlnet_strength')}")
# a stack of images must NOT turn other scalar roles into lists (img2img stays scalar)
pi2i = prof("dev")
fwd, _ = normalize_and_validate(pi2i, "auto", req(), stack)
ok(fwd.get("image_path") == "/tmp/depth.png", "img2img keeps the primary only, never a list")
# the loader only offers stacking where mflux supports it
import inspect as _insp
_flux_cn = D.pick_model_class("dev-controlnet-canny")[0]
_runtime_stacks = "controlnet_paths" in _insp.signature(_flux_cn.__init__).parameters
ok(D.supports_controlnet_stack(_flux_cn) == _runtime_stacks, "stack support mirrors the runtime signature (plural on cv, singular upstream)")
ok(not D.supports_controlnet_stack(D.pick_model_class("krea-2-depth")[0]), "krea2-depth takes a single checkpoint")
print("13. multi-ControlNet stacking (list per net, scalar when single) OK")


# --- negative gated on effective guidance (the 0.18.34 conditional axis) ---
pz = prof("z-image")
fwd, notes = normalize_and_validate(pz, "auto", req(negative_prompt="blurry"), None)
ok("negative_prompt" not in fwd and any("guidance" in n for n in notes),
   "z-image negative dropped+noted at default guidance (effective 0.0)")
fwd, _ = normalize_and_validate(pz, "auto", req(negative_prompt="blurry", guidance=4.0), None)
ok(fwd.get("negative_prompt") == "blurry", "z-image negative forwarded at guidance 4.0")
pk = prof("krea-2")
fwd, notes = normalize_and_validate(pk, "auto", req(negative_prompt="blurry"), None)
ok("negative_prompt" not in fwd and any("guidance" in n for n in notes),
   "krea2 negative dropped+noted at default guidance 1.0")
if D.MageFlow is not None:
    pm = prof("mage-flow")
    fwd, _ = normalize_and_validate(pm, "auto", req(negative_prompt="blurry"), None)
    ok(fwd.get("negative_prompt") == "blurry",
       "mage-flow (non-turbo) negative forwarded: effective default guidance is 5.0")
    print("14. negative gated on effective guidance OK")
else:
    pq = prof("qwen-image")
    fwd, _ = normalize_and_validate(pq, "auto", req(negative_prompt="blurry"), None)
    ok(fwd.get("negative_prompt") == "blurry", "qwen (CFG model) negative forwarded on upstream runtime")
    print("14. negative gated on effective guidance OK (qwen stand-in, no MageFlow)")

# --- TIER 4 extras: signature-gated, inert defaults forward nothing ---
fwd, notes = normalize_and_validate(pz, "auto", req(), None)
for k in ("pid_decode", "pid_degrade_sigma", "shift", "sigma_schedule", "mcf_max_change"):
    ok(k not in fwd, f"inert default '{k}' not forwarded")
if "shift" in pz.gen_kwargs:
    fwd, notes = normalize_and_validate(pz, "auto",
                                        req(shift=3.0, sigma_schedule="cosine", mcf_max_change=0.1), None)
    ok(fwd.get("shift") == 3.0 and fwd.get("sigma_schedule") == "cosine" and fwd.get("mcf_max_change") == 0.1,
       "z-image extras forwarded when set")
if "pid_decode" in pz.gen_kwargs:
    fwd, notes = normalize_and_validate(pz, "auto", req(pid_decode=True, pid_degrade_sigma=0.2), None)
    ok(fwd.get("pid_decode") is True and fwd.get("pid_degrade_sigma") == 0.2, "pid extras forwarded when set")
fwd, notes = normalize_and_validate(prof("qwen"), "auto", req(shift=3.0), None)
ok("shift" not in fwd and any("shift" in n for n in notes), "unsupported extra dropped+noted, never silent")
print("15. TIER 4 signature-gated extras OK")

# ---- 16. Qwen-Image-2.1 roles (txt2img img2img, edit with an optional native mask, Union ControlNet) ----
if D.QwenImage21 is not None:
    fwd, _ = normalize_and_validate(prof("qwen-image-2.1"), "auto", req(), img())
    ok(fwd.get("image_path") == "/tmp/p.png" and fwd.get("image_strength") == 0.6, "qwen21 img2img gets image_path + strength")
    pe = prof("qwen-image-2.1-edit")
    ok(pe.family == "qwen21-edit", "qwen-image-2.1-edit dispatches to the 2.1 edit family")
    fwd, _ = normalize_and_validate(pe, "auto", req(), img())
    ok(fwd.get("image_paths") == ["/tmp/p.png"] and "mask_image" not in fwd, "qwen21-edit runs a full edit without a mask")
    fwd, _ = normalize_and_validate(pe, "auto", req(), img(mask="/tmp/m.png"))
    ok(fwd.get("mask_image") == "/tmp/m.png", "qwen21-edit forwards a connected mask natively")
    ok("image_strength" not in fwd, "qwen21-edit never gets image_strength (instruction edit)")
    pc = prof("qwen-image-2.1-controlnet-union")
    ok(pc.family == "qwen21-controlnet", "qwen-image-2.1-controlnet-union dispatches to the 2.1 ControlNet")
    fwd, _ = normalize_and_validate(pc, "auto", req(), img(mask="/tmp/m.png"))
    ok(fwd.get("controlnet_image_path") == "/tmp/p.png", "qwen21-controlnet gets the control image")
    ok("image_path" not in fwd and "mask_image" not in fwd, "the control image never doubles as the init image")
    ok(fwd.get("controlnet_strength") == 0.6, "qwen21-controlnet gets the chain strength")
    fwd, _ = normalize_and_validate(pe, "auto", req(guidance=4.0), img())
    ok(fwd.get("negative_prompt") == "", "qwen21-edit at guidance > 1 gets an empty negative, as the CLI passes")
    fwd, _ = normalize_and_validate(pe, "auto", req(), img())
    ok("negative_prompt" not in fwd, "no negative is added when guidance stays at the default")
    fwd, _ = normalize_and_validate(prof("qwen-image-2.1"), "auto", req(guidance=4.0), None)
    ok("negative_prompt" not in fwd, "qwen21 txt2img keeps None (an empty negative turns CFG off there anyway)")
    print("16. Qwen-Image-2.1 image roles OK")
else:
    print("16. Qwen-Image-2.1 roles skipped: runtime without QwenImage21")

# --- 17. the download mark follows HF_HUB_CACHE; local model folders; mark-tolerant validation ---
import tempfile
import nodes as N

_saved_env = {k: os.environ.pop(k, None) for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME")}
with tempfile.TemporaryDirectory() as tmp:
    os.environ["HF_HOME"] = os.path.join(tmp, "hfhome")
    ok(N._hf_hub_cache() == os.path.join(tmp, "hfhome", "hub"), "HF_HOME/hub is the cache when HF_HUB_CACHE is unset")
    hub = os.path.join(tmp, "hub")
    os.environ["HF_HUB_CACHE"] = hub
    ok(N._hf_hub_cache() == hub, "HF_HUB_CACHE wins over HF_HOME")
    ok(not N._repo_cached("org/model"), "an absent repo is not cached")
    snap = os.path.join(hub, "models--org--model", "snapshots", "abc")
    os.makedirs(snap)
    open(os.path.join(snap, "model.safetensors"), "w").close()
    ok(N._repo_cached("org/model"), "a repo in HF_HUB_CACHE counts as downloaded")

    roots = [os.path.join(tmp, "a"), os.path.join(tmp, "b")]
    for root, name in ((roots[0], "pack-q4"), (roots[1], "pack-q4"), (roots[1], "other"), (roots[1], "empty")):
        os.makedirs(os.path.join(root, name, "transformer"), exist_ok=True)
        if name != "empty":
            open(os.path.join(root, name, "transformer", "0.safetensors"), "w").close()
    found = N.local_models(roots)
    ok(sorted(found) == ["other", "pack-q4"], "only subfolders with weights are listed")
    ok(found["pack-q4"] == os.path.join(roots[0], "pack-q4"), "the first root wins a duplicate name")
    ok(N.local_models([os.path.join(tmp, "missing")]) == {}, "a missing root is skipped")
for k, v in _saved_env.items():
    os.environ.pop(k, None)
    if v is not None:
        os.environ[k] = v

ok(N.MfluxModelLoader.VALIDATE_INPUTS("schnell") is True, "a clean alias validates")
ok(N.MfluxModelLoader.VALIDATE_INPUTS("schnell" + N.NEEDS_DL) is True, "a marked alias validates")
ok(isinstance(N.MfluxModelLoader.VALIDATE_INPUTS("not-a-model"), str), "an unknown alias is rejected with a message")
ok(N.MfluxModelLoader.VALIDATE_INPUTS(None) is True, "a linked model (None at validation) is left to load")
spec = N.MfluxModelLoader.INPUT_TYPES()["optional"]
ok(list(spec)[-2:] == ["local_model", "low_ram"] and spec["local_model"][0][0] == N.NO_LOCAL, "local_model comes after the older widgets (low_ram is appended after it), (none) first")
print("17. HF cache, local model folders and mark-tolerant validation OK")

print(f"\nALL SELF-TESTS PASSED ({_checks} checks)")
