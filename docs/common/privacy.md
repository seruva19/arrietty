# Privacy and network egress

**No telemetry:** Arrietty collects no telemetry, analytics, usage metrics, or
crash reports, and makes no background phone-home requests. Network access occurs
only when a user invokes a network-capable workflow or command (starting a job
online that prepares a missing/stale backend environment or downloads checkpoints
when `auto_download_checkpoints` is enabled, prewarming environments, or fetching
optional upstream sources).

The interface and backend jobs operate with local files, but local use is not
necessarily offline. Backend environment preparation can contact package
indexes; a missing or outdated managed environment may also be prepared when a
job starts. Model-asset preparation, checkpoint downloads, and explicitly
requested vendor-source fetches can contact their configured services. Gated
assets may require credentials and acceptance of the publisher's terms.

Treat prompts, captions, lyrics, manifests, workflows, checkpoints, generated
files, and logs as potentially sensitive. Keep tokens out of those files and out
of commits; use an environment variable or external secret store where the
relevant service supports it. Review any sharing or retention settings of tools
and dependencies you choose to use.

Offline mode (`hf_hub_offline` on **Weights & Cache Hub** or `offline_mode` on
**Model Assets**, setting `HF_HUB_OFFLINE=1`) disables network-capable asset and
environment preparation as described in the [environment guide](environments.md);
prepare what you need before enabling it. It is not a network sandbox for every
upstream dependency or piece of model code. If egress must be prevented, enforce
that boundary outside Arrietty as well.

The web server requires per-session token authentication by default (`/?token=...` -> `HttpOnly` cookie, `Authorization: Bearer`, or `X-Arrietty-Token`), but it is not a hardened multi-user service. Keep it on loopback by default, never disable authentication on shared machines or in opt-in container bridge mode, and follow the [security guidance](security.md) before arranging remote access.
