from arrietty.model_backends.audiocraft_family import backend_exports

globals().update(backend_exports(backend="jasco", title="JASCO", variants=["jasco-chords-drums-400M", "jasco-chords-drums-1B"], default="jasco-chords-drums-400M"))
