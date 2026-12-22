from arrietty.model_backends.audiocraft_family import backend_exports

globals().update(backend_exports(backend="magnet", title="MAGNeT", variants=["magnet-small-10secs", "magnet-medium-10secs", "magnet-small-30secs", "magnet-medium-30secs"], default="magnet-small-10secs"))
