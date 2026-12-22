# Security

## Reporting a vulnerability

If available, use GitHub's **Security** → **Report a vulnerability** option for this repository to submit a private advisory. Include the affected version or commit, minimal reproduction steps, and the potential impact. Remove credentials and personal information from logs and examples.

If private reporting is unavailable, use a private contact listed on the [maintainer profile](https://github.com/seruva19) to request a secure channel. If none is listed, wait until private reporting is available. Do not open a public issue or post details in comments.

## Local deployment

Arrietty's local server has no authentication or authorization. Keep the default loopback binding (`127.0.0.1`) and do not expose it directly to a LAN, the public internet, or an untrusted reverse proxy. See [security and local deployment](../docs/common/security.md).
