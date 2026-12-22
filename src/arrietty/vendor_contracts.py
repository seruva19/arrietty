from __future__ import annotations

from arrietty.backend_manifest import BACKEND_MANIFESTS, VendorContract

__all__ = ["VENDOR_CONTRACTS", "VendorContract"]

# Projected directly from BackendManifest declarations.
VENDOR_CONTRACTS: dict[str, VendorContract] = {
    backend: manifest.vendor_contract
    for backend, manifest in BACKEND_MANIFESTS.items()
}
