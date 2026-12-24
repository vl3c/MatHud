# Security

## Reporting a vulnerability

Please report it privately with **Report a vulnerability** on the repository's [Security tab](https://github.com/vl3c/MatHud/security), not in a public issue. Say what an attacker could do and how to reproduce it. If the button is missing, open an issue that asks for a private contact, without the details.

Only the current `main` branch gets fixes.

## What to know when running MatHud

1. MatHud is made to run on your own computer. There it needs no login, answers only to local host names and refuses requests from other web sites.
2. API keys stay on the server, in `.env` or the environment. Conversations in `logs/` and saved workspaces are plain text.
3. When it is hosted, everyone with the access code shares one workspace folder and spends your API credit. Use a long passphrase as `AUTH_PIN`, and HTTPS.
