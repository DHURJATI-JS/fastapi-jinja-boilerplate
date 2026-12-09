"""Fast end-to-end smoke test of the most important behaviours."""

from __future__ import annotations

from tests.conftest import NONCE_ATTR_RE, NONCE_HEADER_RE, get_csrf, register


def test_home_page_renders_with_matching_csp_nonce(client):
    response = client.get("/")
    assert response.status_code == 200
    header_nonces = NONCE_HEADER_RE.findall(response.headers["content-security-policy"])
    body_nonces = set(NONCE_ATTR_RE.findall(response.text))
    assert header_nonces and body_nonces == {header_nonces[0]}
    assert response.headers["x-content-type-options"] == "nosniff"


def test_register_login_logout_flow(client):
    email = register(client)
    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200 and email in dashboard.text

    token = get_csrf(client, "/dashboard")
    response = client.post("/auth/logout", data={"csrf_token": token}, follow_redirects=False)
    assert response.status_code == 303
    assert client.get("/dashboard", follow_redirects=False).status_code == 303  # -> login page


def test_post_without_csrf_token_is_rejected(client):
    get_csrf(client)  # establishes the session
    response = client.post("/auth/login", data={"email": "a@b.c", "password": "x"})
    assert response.status_code == 403
