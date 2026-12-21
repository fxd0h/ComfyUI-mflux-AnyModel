"""MemorySaver wiring: one-shot registration, no stacked preview, release drops the handle.

No weights. Run from this directory's parent with the ComfyUI interpreter or any
Python that can import the node modules:

    python tests/test_memory_policy.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import memory_policy as mp
import nodes


def check(name, cond):
    assert cond, f"FAIL: {name}"
    print(f"  ok  {name}")


class FakeRegistry:
    def __init__(self):
        self.before_loop, self.in_loop, self.after_loop, self.interrupt = [], [], [], []

    def register(self, cb):
        for attr in ("before_loop", "in_loop", "after_loop", "interrupt"):
            if hasattr(cb, "call_" + attr):
                getattr(self, attr).append(cb)


class FakeCallback:
    def __init__(self, name):
        self.name = name

    def call_in_loop(self, *args, **kwargs):
        return None


class FakeInstance:
    def __init__(self):
        self.callbacks = FakeRegistry()


print("saver_settings")
check("off is none", mp.saver_settings(False, False, 0) is None)
on = mp.saver_settings(True, False, 0)
check("one image drops both modules", on["keep_transformer"] is False and on["keep_text_encoder"] is False)
check("cache cap is 1 GB", on["cache_limit_bytes"] == 1000**3)
kept = mp.saver_settings(True, True, 0)
check("keep_loaded retains both modules", kept["keep_transformer"] is True and kept["keep_text_encoder"] is True)
multi = mp.saver_settings(True, False, 2)
check("two references keep the transformer only", multi["keep_transformer"] is True and multi["keep_text_encoder"] is False)

print("CallbackWindow")
inst = FakeInstance()
existing = FakeCallback("existing")
inst.callbacks.register(existing)
saver = FakeCallback("saver")
preview = FakeCallback("preview")
with mp.CallbackWindow(inst, [saver, preview]):
    names = [cb.name for cb in inst.callbacks.in_loop]
    check("saver and preview are both registered", names == ["existing", "saver", "preview"])
check("window restores the registry", [cb.name for cb in inst.callbacks.in_loop] == ["existing"])
for _ in range(5):
    with mp.CallbackWindow(inst, [FakeCallback("saver"), FakeCallback("preview")]):
        pass
check("five runs do not stack callbacks", len(inst.callbacks.in_loop) == 1)

print("release_model")
handle = type("H", (), {"instance": inst})()
cache = {"key": ("k",), "model": inst}
mp.release_model(handle, cache)
check("handle no longer owns the module", handle.instance is None)
check("loader cache no longer owns the module", cache["model"] is None and cache["key"] is None)

print("low_ram is on the loader signature and defaults on")
import inspect
params = inspect.signature(nodes.MfluxModelLoader.load).parameters
check("load takes low_ram", "low_ram" in params)
check("low_ram defaults on", params["low_ram"].default is True)
check("low_ram is the last parameter", list(params)[-1] == "low_ram")

print("keep_loaded off makes the loader run again on every queue")
import math
changed = nodes.MfluxModelLoader.IS_CHANGED
check("keep_loaded off is never 'unchanged' (NaN)", math.isnan(changed(model="schnell", keep_loaded=False)))
check("keep_loaded on keeps ComfyUI's cache", changed(model="schnell", keep_loaded=True) == changed(model="schnell", keep_loaded=True))

print("LowRamState restores the cache limit and the tiling config")
import mlx.core as mx
mx.set_cache_limit(7 * 1000**3)
with mp.LowRamState(FakeInstance(), True):
    check("the cap is in force inside the run", mx.set_cache_limit(mp.CACHE_LIMIT_BYTES) == mp.CACHE_LIMIT_BYTES)
check("the previous cache limit is back after the run", mx.set_cache_limit(7 * 1000**3) == 7 * 1000**3)
plain = FakeInstance()
with mp.LowRamState(plain, True):
    plain.tiling_config = "TilingConfig()"
check("a tiling config the run added is removed", not hasattr(plain, "tiling_config"))
own = FakeInstance()
own.tiling_config = "mine"
with mp.LowRamState(own, True):
    own.tiling_config = "TilingConfig()"
check("a tiling config the model already had is kept", own.tiling_config == "mine")
with mp.LowRamState(FakeInstance(), False):
    mx.set_cache_limit(3 * 1000**3)
check("low_ram off leaves the limit alone", mx.set_cache_limit(7 * 1000**3) == 3 * 1000**3)

print("no shell hooks")
check("memory_policy runs no commands", not hasattr(mp, "run_hook"))
src = open(os.path.join(os.path.dirname(os.path.abspath(mp.__file__)), "nodes.py")).read()
check("nodes.py reads no MFLUX_BEFORE_LOAD / MFLUX_AFTER_FREE", "MFLUX_BEFORE_LOAD" not in src and "MFLUX_AFTER_FREE" not in src)

print("two samplers on one keep_loaded-off loader")
import PIL.Image
import mflux_dispatch as D
import capability as C


class GenInstance(FakeInstance):
    def generate_image(self, **kwargs):
        return PIL.Image.new("RGB", (8, 8))


builds = []


def fake_reload():
    builds.append(1)
    return GenInstance(), ""


cls, fam = D.pick_model_class("schnell")
h = nodes.MfluxModelHandle(
    instance=GenInstance(), family=fam, model_config=None, alias="schnell",
    profile=C.build_profile(cls, fam), cache_key=("k",), free_comfy_first=False,
    keep_loaded=False, low_ram=True, reload=fake_reload,
)
sampler = nodes.MfluxModelSampler()
mx.set_cache_limit(7 * 1000**3)
for i in range(2):
    sampler.generate(h, "a cat", "auto", width=64, height=64, live_preview=False)
    check(f"sampler {i + 1} ran and released the model", h.instance is None)
check("the second sampler reloaded once", len(builds) == 1)
check("the low_ram cap did not outlive the runs", mx.set_cache_limit(7 * 1000**3) == 7 * 1000**3)
check("repr stays shallow with a reload attached", "reload" not in repr(h))

print("all memory-policy checks passed")
