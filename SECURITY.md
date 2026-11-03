# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[security advisories](https://github.com/mbettsteller/modelyard/security/advisories/new) ("Report a vulnerability"
on the Security tab), not as a public issue. Include steps to reproduce and the
affected version or commit. You should get a reply within a few days.

## Things to know before exposing the stack

- `llama-server` has **no authentication**. Anyone who can reach its port can
  use the model.
- `BIND_ADDRESS` defaults to `127.0.0.1`, so both llama-server and Open WebUI
  are reachable from this machine only. Set it to `0.0.0.0` only on a trusted
  network, or put an authenticating reverse proxy in front.
- Open WebUI's first registered account becomes the admin. Create it right
  after the first start.
- llama-server mounts the model directories read-only. The `ollama` service
  mounts `OLLAMA_STORE` read-write so Open WebUI can pull and delete models.
