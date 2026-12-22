# MuseGran — upstream notice

Source: https://github.com/xiaomi-research/musegran at commit
`30004b8562f52c73e0a909133793cc232dbe3e9a`, Apache-2.0. The upstream license
is retained as `LICENSE`.

This sparse snapshot contains the model runtime, configurations, score tools,
training and inference entry points, and project metadata. Upstream example MP3
and data files are not redistributed. Model checkpoints remain separate Zenodo
assets and are not bundled here.

Arrietty adds optional paths for offline T5, Qwen, and GLAP component snapshots
while retaining the upstream identifiers as defaults. GLAP requires external
custom Python model code; that code must be separately pinned and verified
before MuseGran-Co is enabled. Beat annotation arrays are loaded without object
deserialization.
