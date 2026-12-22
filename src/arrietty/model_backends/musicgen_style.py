from arrietty.model_backends.audiocraft_family import backend_exports

globals().update(backend_exports(backend="musicgen_style", title="MusicGen Style", variants=["musicgen-style"], default="musicgen-style"))
