from arrietty.model_backends.audio_diffusion_family import backend_exports

globals().update(backend_exports(
    backend="audioldm", title="AudioLDM",
    variants=["audioldm-s-full-v2", "audioldm-m-full", "audioldm-l-full"],
    default_variant="audioldm-s-full-v2",
))
