from arrietty.model_backends.audio_diffusion_family import backend_exports

globals().update(backend_exports(
    backend="tango", title="TANGO",
    variants=["tango", "tango-full", "tango-music-af-ft-mc"],
    default_variant="tango-music-af-ft-mc", needs_vendor=True,
))
