"""Apply absolute, step-indexed multipliers to one unfused FLUX transformer LoRA."""
from contextlib import contextmanager
import math


def validate_schedule(scales, steps):
    if len(scales) != steps or not all(math.isfinite(x) and 0 < x <= 8 for x in scales):
        raise ValueError("Expected one finite LoRA multiplier in (0, 8] per sampling step")
    return list(scales)


@contextmanager
def scheduled_lora(pipe, scales):
    """One context per batch. Restore PEFT scaling even if the pipeline fails."""
    if scales is None:
        yield {}
        return
    from peft.tuners.lora.layer import LoraLayer

    layers = [m for m in pipe.transformer.modules() if isinstance(m, LoraLayer)]
    if not layers or any(m.disable_adapters or m.merged or len(m.active_adapters) != 1 for m in layers):
        raise ValueError("A single enabled, unmerged FLUX LoRA is required")
    adapter = layers[0].active_adapters[0]
    if any(m.active_adapters != [adapter] or adapter not in m.scaling for m in layers):
        raise ValueError("Inconsistent FLUX LoRA adapters")
    original = [m.scaling[adapter] for m in layers]

    def apply(multiplier):
        for layer, weight in zip(layers, original):
            layer.scaling[adapter] = weight * multiplier

    def advance(pipeline, step, timestep, kwargs):
        if step + 1 < len(scales) and scales[step + 1] != scales[step]:
            apply(scales[step + 1])
        return kwargs

    try:
        apply(scales[0])
        yield {"callback_on_step_end": advance}
    finally:
        apply(1.0)
