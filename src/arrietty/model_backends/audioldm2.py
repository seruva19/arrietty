from arrietty.model_backends.audio_diffusion_family import backend_exports

globals().update(backend_exports(
    backend="audioldm2", title="AudioLDM2",
    variants=["audioldm2-full", "audioldm2-music-665k", "audioldm2-full-large-1150k"],
    default_variant="audioldm2-music-665k",
))
