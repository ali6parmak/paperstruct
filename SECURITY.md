# Security policy

Paperstruct is local-first by default: the Python package, CLI and default server bind to `127.0.0.1`, store data under the local data directory, and only send document content to an AI provider when you explicitly configure one.

## Reporting a vulnerability

Please do **not** open a public issue for security-sensitive reports. Instead, open a private security advisory through GitHub:

https://github.com/ali6parmak/paperstruct/security/advisories/new

Include the affected version, a reproduction, and the potential impact. We will acknowledge reports and coordinate a fix and disclosure.

## Hosted deployments

If you expose Paperstruct beyond trusted localhost:

- Put authentication and TLS in front of the service; there is no built-in user authentication for the REST API or web UI.
- Set `PAPERSTRUCT_MAX_UPLOAD_MB` and `PAPERSTRUCT_MAX_PAGES` for your resource budget.
- Keep `PAPERSTRUCT_DATA_DIR` and `PAPERSTRUCT_CACHE_DIR` on persistent, access-controlled volumes.
- Do not put provider API keys into the browser; configure them server-side with environment variables or `.env`.
- MCP runs over stdio with the local user's permissions. Only allow trusted local clients to launch it.
- Run one API process per data directory; SQLite WAL is used but there is no distributed coordinator.
- Treat uploaded PDFs and generated artifacts as untrusted user data; back up and expire them according to your policy.
