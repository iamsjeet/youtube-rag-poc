# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` (`main`) | Yes |

## Reporting a Vulnerability

- **Do not** open a public GitHub issue for security vulnerabilities, exposed credentials, or exploit details.
- Report privately via GitHub **Private Vulnerability Reporting** (Security tab → *Report a vulnerability*), if enabled on the repository, or contact the repository maintainer directly through a private channel.
- Include the affected component, reproduction steps (redacted), and impact — **never** include real API keys, tokens, or private transcripts.

## Credential Exposure

If you suspect a Gemini API key has been exposed:
1. Revoke the key immediately in Google AI Studio.
2. Follow the rotation and incident response procedure in [docs/security.md](docs/security.md).
