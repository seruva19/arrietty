from arrietty.model_backends.audio_diffusion_family import backend_exports

globals().update(backend_exports(
    backend="tango2", title="TANGO 2",
    variants=["tango2", "tango2-full"],
    default_variant="tango2", needs_vendor=True, dpo=True,
))
