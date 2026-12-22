"""Compatibility CLI for the installed authentic LaDA-Band MuCodec bridge."""

from arrietty import lada_band_codec as _bridge

# Expose bridge helpers, including private helpers, for compatibility. Reusable
# callers and monkeypatches should target arrietty.lada_band_codec directly.
globals().update({name: value for name, value in vars(_bridge).items()
                  if not name.startswith("__")})

if __name__ == "__main__":
    raise SystemExit(_bridge.main())
