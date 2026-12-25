"""Security building blocks: password hashing, session tokens, cookies, CSRF, client addresses,
rate limiting and device cookies. See docs/security.md for the threat model behind each one.

Nothing here touches HTTP routing or SQL; authentication routes compose these pieces.
"""
