from arrietty.model_backends.audiocraft_family import backend_exports

globals().update(backend_exports(backend="audiogen", title="AudioGen", variants=["audiogen-medium"], default="audiogen-medium"))

READINESS = {
    "support": "implemented",
    "note": (
        "Text-to-sound on MusicGen's architecture: a 1.5B LM over a 16 kHz EnCodec with four "
        "codebooks at 50 Hz, trained on ten-second segments. Captions describe sounds, not music."
    ),
    "terms": "MIT code; CC-BY-NC-4.0 weights.",
    "non_commercial": True,
}
