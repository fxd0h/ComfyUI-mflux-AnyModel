"""Turn on mflux's own MemorySaver for one generate call, then drop the model.

The mflux CLI always registers MemorySaver. Without it the MLX cache keeps every
freed step buffer, and a 4-bit pack that starts near 10 GB finishes near 50 GB.
`--low-ram` is that callback with a 1 GB cache cap: the text encoder is dropped
after encoding, and the transformer is dropped before the VAE decode when this
run does not need it again.

The callback is registered only for the generate call. A keep_loaded model would
otherwise stack one saver per run, because its CallbackRegistry survives.
`keep_loaded` keeps the text encoder and the transformer on the module so the
next prompt can reuse them. The cache cap still applies for that run.

MemorySaver also changes state that outlives the run: `mx.set_cache_limit` is
global to the process, and it puts a TilingConfig on models that allow tiling.
LowRamState puts both back afterwards, so turning low_ram off takes effect on
the next run, kept model included.
"""
import gc

# Decimal GB, matching mflux's CLI (`cache_limit_bytes or 1000**3`).
CACHE_LIMIT_BYTES = 1000**3


def saver_settings(low_ram, keep_loaded, n_images):
    """Arguments for MemorySaver, or None when low_ram is off.

    More than one reference image keeps the transformer through the decode, which
    is what the CLI does (`len(images) > 1`). The text encoder is only kept when
    the model itself stays loaded for another prompt.
    """
    if not low_ram:
        return None
    return {
        "keep_transformer": bool(keep_loaded) or int(n_images) > 1,
        "keep_text_encoder": bool(keep_loaded),
        "cache_limit_bytes": CACHE_LIMIT_BYTES,
    }


def make_saver(instance, low_ram, keep_loaded, n_images):
    settings = saver_settings(low_ram, keep_loaded, n_images)
    if settings is None:
        return None
    from mflux.callbacks.instances.memory_saver import MemorySaver
    return MemorySaver(model=instance, **settings)


class LowRamState:
    """Snapshot what MemorySaver changes outside the run, and restore it on exit.

    Enter before make_saver: the saver sets the cache limit and the tiling config
    in its constructor. mx.set_cache_limit returns the previous limit, so setting
    the 1 GB cap here (the saver sets the same value) is how the old one is read.
    Inactive (low_ram off) it does nothing.
    """

    _UNSET = object()

    def __init__(self, instance, active):
        self.instance = instance
        self.active = bool(active)
        self.prev_limit = None
        self.prev_tiling = self._UNSET

    def __enter__(self):
        if not self.active:
            return self
        if self.instance is not None:
            self.prev_tiling = getattr(self.instance, "tiling_config", self._UNSET)
        try:
            import mlx.core as mx
            self.prev_limit = mx.set_cache_limit(CACHE_LIMIT_BYTES)
        except Exception:
            self.prev_limit = None
        return self

    def __exit__(self, *exc):
        if not self.active:
            return False
        if self.prev_limit is not None:
            try:
                import mlx.core as mx
                mx.set_cache_limit(self.prev_limit)
            except Exception:
                pass
        inst = self.instance
        if inst is not None:
            try:
                if self.prev_tiling is self._UNSET:
                    if "tiling_config" in getattr(inst, "__dict__", {}):
                        del inst.tiling_config
                else:
                    inst.tiling_config = self.prev_tiling
            except Exception:
                pass
        return False


class CallbackWindow:
    """Register callbacks for one generate call and restore the registry after.

    Same contract as preview._RegistryGuard: snapshot the four lists, register,
    restore on the way out, including when generate raises. A missing registry
    is a no-op so a fake or a partial model does not crash the node.
    """

    def __init__(self, instance, callbacks):
        self.instance = instance
        self.callbacks = [cb for cb in callbacks if cb is not None]
        self.registry = None
        self.saved = None

    def __enter__(self):
        reg = getattr(self.instance, "callbacks", None)
        self.registry = reg
        if reg is None:
            return self
        self.saved = (
            list(reg.before_loop), list(reg.in_loop),
            list(reg.after_loop), list(reg.interrupt),
        )
        for cb in self.callbacks:
            reg.register(cb)
        return self

    def __exit__(self, *exc):
        reg, saved = self.registry, self.saved
        if reg is not None and saved is not None:
            reg.before_loop, reg.in_loop, reg.after_loop, reg.interrupt = saved
        return False


def release_model(handle, cache):
    """Drop the MLX module the handle owns and clear MLX's cache.

    Clearing the loader cache dict is not enough: the handle returned to the
    graph still owns the module, and ComfyUI's /free does not see MLX allocations.
    """
    inst = getattr(handle, "instance", None)
    handle.instance = None
    if cache is not None and cache.get("model") is inst:
        cache["key"] = None
        cache["model"] = None
    del inst
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass
