"""URL parameter filtering: ``safe_relative_path``, ``ParamFilter``, ``is_safe_redirect``.

Plus the end-to-end view through the real app: the home page shows the raw ``args``
(auto-escaped, never executable) next to the filtered ``params``.
"""

from __future__ import annotations

import html
import ntpath
import os
import posixpath
import random
import re

import pytest
from starlette.datastructures import QueryParams
from starlette.requests import Request

from app.core.config import Settings
from app.core.url_params import ParamFilter, filter_url_params, is_safe_redirect, safe_relative_path
from tests.conftest import NONCE_ATTR_RE, NONCE_HEADER_RE

DEFAULT_BLOCKLIST = frozenset({"password", "passwd", "secret", "token", "api_key", "csrf_token"})


def assert_contained(result: str) -> None:
    """``result`` can never point outside the base directory it is joined to (any OS)."""
    assert "\x00" not in result
    assert "\\" not in result
    assert not result.startswith("/")
    assert not re.match(r"^[A-Za-z]:", result), f"drive letter survived: {result!r}"
    assert ".." not in result.split("/")
    assert ntpath.splitdrive(result)[0] == ""
    assert not ntpath.isabs(result) and not posixpath.isabs(result)
    joined = ntpath.normpath(ntpath.join("C:\\base", result))
    assert joined == "C:\\base" or joined.startswith("C:\\base\\"), (result, joined)
    joined_posix = posixpath.normpath(posixpath.join("/base", result))
    assert joined_posix == "/base" or joined_posix.startswith("/base/"), (result, joined_posix)


# ============================================================= safe_relative_path
@pytest.mark.parametrize(("value", "expected"), [
    # POSIX style
    ("css/app.css", "css/app.css"),
    ("css/./app.css", "css/app.css"),
    ("a//b///c", "a/b/c"),
    ("a/b/", "a/b"),
    ("../../etc/passwd", "etc/passwd"),
    ("/etc/passwd", "etc/passwd"),
    ("a/../../b", "b"),
    ("a/b/../../..", ""),
    ("....//....//etc", "..../..../etc"),  # dot runs that are not ".." are plain names
    (".../x", ".../x"),
    ("dir/.hidden", "dir/.hidden"),
    # Windows style
    (r"C:\Windows\..\..\boot.ini", "boot.ini"),
    (r"..\..\windows\win.ini", "windows/win.ini"),
    (r"a\b", "a/b"),
    ("c:/foo/bar", "foo/bar"),
    ("C:foo", "foo"),  # drive-relative
    ("C:", ""),
    ("D:\\", ""),
    ("C:/../../x", "x"),
    # UNC / device paths
    (r"\\server\share\file.txt", "file.txt"),
    ("//server/share/file.txt", "file.txt"),
    (r"\\?\C:\x\y", "x/y"),
    (r"\\.\pipe\x", "x"),
    # NUL bytes / empty / only separators / only dots
    ("foo\x00bar", "foobar"),
    ("\x00", ""),
    ("..\x00/..\x00/etc", "etc"),
    ("", ""),
    (".", ""),
    ("..", ""),
    ("/", ""),
    ("\\", ""),
    ("///", ""),
])
def test_safe_relative_path(value, expected):
    result = safe_relative_path(value)
    assert result == expected
    assert_contained(result)


def test_safe_relative_path_is_idempotent():
    for value in ("../a/./b/../c", r"C:\x\..\y", "a/b", "", "//srv/share/f"):
        once = safe_relative_path(value)
        assert safe_relative_path(once) == once


def _fuzz_values(alphabet: list[str], seed: int, count: int = 3000) -> list[str]:
    rng = random.Random(seed)  # deterministic
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12))) for _ in range(count)]


def test_safe_relative_path_fuzz_never_escapes():
    alphabet = ["..", ".", "/", "\\", "a", "b", "\x00", " ", "//", "\\\\", "?", "*", "...", "~"]
    for value in _fuzz_values(alphabet, seed=1234):
        assert_contained(safe_relative_path(value))


DRIVE_ESCAPES = [
    "/C:/Windows/win.ini",  # leading separator, then a drive
    "\\C:\\Windows\\win.ini",
    "a/../C:/Windows/win.ini",  # ".." resolution exposes a drive
    "./C:/x",
    "..\\..\\E:\\data",
    "/d:secret.txt",  # drive-relative path on ANOTHER drive
    "C:/d:secret.txt",  # only the first drive is stripped
    "C:\\D:\\x",
    "\\\\?\\C:\\D:\\x",
]


@pytest.mark.parametrize("value", DRIVE_ESCAPES)
def test_safe_relative_path_strips_every_drive(value):
    assert_contained(safe_relative_path(value))


def test_safe_relative_path_fuzz_with_drive_letters_never_escapes():
    alphabet = ["..", ".", "/", "\\", "a", "C:", "c:", "d:", ":", "//", "\\\\", "\x00", "..."]
    for value in _fuzz_values(alphabet, seed=4321):
        assert_contained(safe_relative_path(value))


@pytest.mark.parametrize("value", ["/C:/Windows/win.ini", "\\C:\\Windows\\win.ini", "/d:secret.txt"])
def test_filtered_path_values_never_carry_a_drive(value):
    assert_contained(ParamFilter().clean_value(value))


@pytest.mark.skipif(os.name != "nt", reason="drive letters only resolve outside the folder on Windows")
def test_static_asset_url_never_stats_files_outside_the_folder(app, tmp_path):
    outside = tmp_path / "private.txt"  # outside every static folder
    outside.write_text("not a static asset", encoding="utf-8")
    url = app.state.static.asset_url("/" + outside.as_posix())
    assert "?v=" not in url, url


# ================================================================= ParamFilter values
@pytest.mark.parametrize(("value", "expected"), [
    ("<script>alert(1)</script>", "scriptalert(1)/script"),
    ("a'b\"c`d<e>f", "abcdef"),
    ("  padded  ", "padded"),
    ("hello\u200bworld", "helloworld"),  # zero-width space
    ("a\u200c\u200d\u2060\ufeffb", "ab"),  # ZWNJ, ZWJ, word joiner, BOM
    ("left\u202eright", "leftright"),  # RTL override
    ("x\u2066y\u2069z", "xyz"),  # bidi isolates
    ("bell\x07nul\x00del\x7fc1\x85", "bellnuldelc1"),  # C0 / DEL / C1 controls
    ("line1\r\nline2", "line1  line2"),
    ("tab\there", "tab here"),
    ("\ufb01le", "file"),  # NFKC: the "fi" ligature
    ("\uff21\uff22\uff23", "ABC"),  # NFKC: full-width letters
    ("../../etc/passwd", "etc/passwd"),  # path-like values are normalised
    (r"C:\Windows\win.ini", "Windows/win.ini"),
    ("/abs/path", "abs/path"),
    ("a/b", "a/b"),
    ("plain text, with punctuation!", "plain text, with punctuation!"),
    ("https://example.com/page?x=1", "https://example.com/page?x=1"),
    ("", ""),
])
def test_clean_value(value, expected):
    assert ParamFilter().clean_value(value) == expected


@pytest.mark.parametrize("value", [
    "javascript:alert(1)",
    "JaVaScRiPt:alert(1)",
    "  javascript:alert(1)",
    "javascript :alert(1)",
    "\tjavascript:alert(1)",
    "\u200bjavascript:alert(1)",  # zero-width prefix is removed first
    "java\x00script:alert(1)",  # NUL inside the scheme is removed first
    "\uff4a\uff41\uff56\uff41\uff53\uff43\uff52\uff49\uff50\uff54:alert(1)",  # full-width (NFKC)
    "vbscript:msgbox(1)",
    "VBScript:x",
    "data:text/html,<script>alert(1)</script>",
    "DATA:text/html;base64,PHNjcmlwdD4=",
])
def test_script_capable_schemes_are_dropped(value):
    assert ParamFilter().clean_value(value) == ""


@pytest.mark.parametrize("value", [
    '"javascript:alert(1)"',
    "<javascript:alert(1)",
    "java<>script:alert(1)",
    "`javascript:alert(1)`",
    "/javascript:alert(1)",
    "../javascript:alert(1)",
    "./javascript:alert(1)",
    "C:javascript:alert(1)",
    "\\javascript:alert(1)",
    "/data:text/html,x",
])
def test_script_schemes_cannot_be_reassembled_by_later_cleaning_steps(value):
    cleaned = ParamFilter().clean_value(value)
    assert not re.match(r"^\s*(javascript|vbscript|data)\s*:", cleaned, re.IGNORECASE), cleaned


def test_max_length_is_applied_after_cleaning():
    pf = ParamFilter(max_length=10)
    assert pf.clean_value("x" * 600) == "x" * 10
    assert pf.clean_value("<" * 50 + "abc") == "abc"  # stripped characters do not count
    assert ParamFilter().clean_value("y" * 600) == "y" * 512


def test_strip_html_can_be_disabled():
    pf = ParamFilter(strip_html=False)
    assert pf.clean_value("<b>bold</b>") == "<b>bold</b>"
    assert pf.clean_value("javascript:alert(1)") == ""  # schemes are still dropped
    assert pf.clean_value("a\u200bb") == "ab"


def test_non_string_values_are_stringified():
    pf = ParamFilter()
    assert pf.clean_value(42) == "42"
    assert pf.clean_value(None) == "None"


# =================================================================== ParamFilter keys
@pytest.mark.parametrize(("key", "expected"), [
    ("page", "page"),
    ("a.b", "a.b"),
    ("a-b_c", "a-b_c"),
    ("items[0]", "items[0]"),
    ("x" * 64, "x" * 64),
    (" page ", "page"),
    ("\uff50\uff41\uff47\uff45", "page"),  # full-width -> NFKC
    ("", None),
    ("   ", None),
    ("x" * 65, None),
    ("bad key", None),
    ("<script>", None),
    ("a/b", None),
    ("k\u200b", None),
    ("ключ", None),
    ("a=b", None),
])
def test_clean_key(key, expected):
    assert ParamFilter().clean_key(key) == expected


@pytest.mark.parametrize("key", ["password", "PASSWORD", "PassWord", "Token", "CSRF_TOKEN", "Api_Key"])
def test_blocklist_is_case_insensitive(key):
    pf = ParamFilter(blocklist=DEFAULT_BLOCKLIST)
    assert pf.clean_key(key) is None
    assert pf.clean_key("username") == "username"


def test_allowlist_is_case_insensitive_and_exclusive():
    pf = ParamFilter(allowlist=frozenset({"page", "q"}))
    assert pf.clean_key("page") == "page"
    assert pf.clean_key("PAGE") == "PAGE"
    assert pf.clean_key("Q") == "Q"
    assert pf.clean_key("other") is None


def test_blocklist_beats_allowlist():
    pf = ParamFilter(allowlist=frozenset({"token", "page"}), blocklist=frozenset({"token"}))
    assert pf.clean_key("token") is None
    assert pf.clean_key("page") == "page"


def test_directly_built_mixed_case_lists_still_match():
    blocking = ParamFilter(blocklist=frozenset({"SessionId", "API_KEY"}))
    assert blocking.clean_key("SessionId") is None
    assert blocking.clean_key("api_key") is None
    allowing = ParamFilter(allowlist=frozenset({"Page"}))
    assert allowing.clean_key("Page") == "Page"


# ================================================================== ParamFilter.apply
def test_apply_multi_values_become_lists():
    result = ParamFilter().apply(QueryParams("tag=a&tag=b&tag=<c>&single=1"))
    assert result == {"tag": ["a", "b", "c"], "single": "1"}


def test_apply_drops_invalid_and_blocked_keys():
    query = QueryParams([("ok", "1"), ("bad key", "x"), ("password", "hunter2"), ("<k>", "v"),
                         ("TOKEN", "abc"), ("x" * 65, "long")])
    assert ParamFilter(blocklist=DEFAULT_BLOCKLIST).apply(query) == {"ok": "1"}


def test_apply_earlier_sources_win_path_params_over_query():
    path_params = {"item_id": "42"}
    query = QueryParams("item_id=999&item_id=1000&page=2")
    assert ParamFilter().apply(path_params, query) == {"item_id": "42", "page": "2"}


def test_apply_max_count_limits_keys_and_values():
    pf = ParamFilter(max_count=3)
    query = QueryParams("&".join(f"k{i}={i}" for i in range(10)))
    result = pf.apply(query)
    assert result == {"k0": "0", "k1": "1", "k2": "2"}
    many_values = pf.apply(QueryParams("v=1&v=2&v=3&v=4&v=5"))
    assert many_values == {"v": ["1", "2", "3"]}
    # Once the cap is reached, later sources are ignored entirely.
    assert pf.apply({"a": "1", "b": "2", "c": "3"}, {"d": "4"}) == {"a": "1", "b": "2", "c": "3"}


def test_apply_accepts_mappings_lists_and_pairs():
    pf = ParamFilter()
    assert pf.apply({"a": ["1", "<2>"], "b": ("x",), "c": 3}) == {"a": ["1", "2"], "b": "x", "c": "3"}
    assert pf.apply([("a", "1"), ("a", "2"), ("b", "../x")]) == {"a": ["1", "2"], "b": "x"}
    assert pf.apply() == {}


def test_apply_keys_normalising_to_the_same_name_are_merged():
    result = ParamFilter().apply([("page", "1"), ("\uff50\uff41\uff47\uff45", "2")])
    assert result == {"page": ["1", "2"]}


def test_filter_url_params_for_a_request():
    scope = {
        "type": "http", "method": "GET", "path": "/items/42", "headers": [],
        "query_string": b"item_id=evil&q=%3Cb%3Ehi%3C%2Fb%3E&password=x&next=javascript%3Aalert(1)",
        "path_params": {"item_id": "42"},
    }
    request = Request(scope)
    assert filter_url_params(request, ParamFilter(blocklist=DEFAULT_BLOCKLIST)) == {
        "item_id": "42", "q": "bhi/b", "next": "",
    }
    # The default filter comes from the settings (blocklist from os.environ / defaults).
    assert "password" not in filter_url_params(request)


# ======================================================================= from_settings
def test_from_settings_lowercases_lists_and_clamps_limits():
    settings = Settings(URL_PARAM_ALLOWLIST="Page,Q", URL_PARAM_BLOCKLIST="Secret, API_KEY ",
                        URL_PARAM_MAX_LENGTH=0, URL_PARAM_MAX_COUNT=-5, URL_PARAM_STRIP_HTML=False)
    pf = ParamFilter.from_settings(settings)
    assert pf.allowlist == frozenset({"page", "q"})
    assert pf.blocklist == frozenset({"secret", "api_key"})
    assert pf.max_length == 1 and pf.max_count == 1
    assert pf.strip_html is False


def test_from_settings_reads_the_environment(monkeypatch):
    monkeypatch.setenv("URL_PARAM_BLOCKLIST", "Foo,bar")
    monkeypatch.setenv("URL_PARAM_ALLOWLIST", "foo,bar,page")
    monkeypatch.setenv("URL_PARAM_MAX_LENGTH", "5")
    pf = ParamFilter.from_settings(Settings())
    assert pf.apply(QueryParams("FOO=1&Bar=2&page=123456789&other=x")) == {"page": "12345"}


def test_default_settings_block_secrets():
    pf = ParamFilter.from_settings(Settings())
    assert pf.blocklist >= DEFAULT_BLOCKLIST
    assert pf.max_length == 512 and pf.max_count == 64 and pf.strip_html is True


# ===================================================================== is_safe_redirect
@pytest.mark.parametrize(("target", "safe"), [
    ("/ok", True),
    ("/ok?x=1", True),
    ("/ok?next=https://evil.example", True),  # still a local path
    ("/ok#fragment", True),
    ("/a/b/c", True),
    ("  /ok", True),  # surrounding whitespace is ignored
    ("/%2F%2Fevil.example", True),  # encoded slashes stay a path on this host
    ("//evil.example", False),
    ("///evil.example", False),
    (" //evil.example", False),
    ("/\\evil.example", False),
    ("\\/evil.example", False),
    ("\\\\evil.example", False),
    ("/ok\\..\\x", False),
    ("https://evil.example", False),
    ("http://evil.example/ok", False),
    ("javascript:alert(1)", False),
    ("JAVASCRIPT:alert(1)", False),
    ("data:text/html,x", False),
    ("evil.example", False),
    ("ok", False),
    ("/\t/evil.example", False),  # browsers drop tabs/newlines -> //evil.example
    ("/\n/evil.example", False),
    ("/\r/evil.example", False),
    ("/ok\x00", False),
    ("/\u200b/evil.example", False),
    ("/\u202e/x", False),
    ("", False),
    ("   ", False),
    (None, False),
])
def test_is_safe_redirect(target, safe):
    assert is_safe_redirect(target) is safe


# ========================================================================== via the app
def _pre_block(text: str, heading: str) -> str:
    match = re.search(rf"<h4>{heading}[^<]*</h4>\s*<pre>(.*?)</pre>", text, re.DOTALL)
    assert match, f"no <pre> block after the {heading!r} heading"
    return match.group(1)


def test_home_page_shows_raw_args_escaped_and_filtered_params(client):
    response = client.get("/", params=[
        ("name", "<script>alert(1)</script>"),
        ("file", "../../etc/passwd"),
        ("page", "2"),
        ("tag", "a"),
        ("tag", "b"),
        ("password", "hunter2"),
        ("next", "javascript:alert(1)"),
        ("bad key", "x"),
        ("bidi", "a\u200bb\u202ec"),
        ("attr", '" onmouseover="alert(1)'),
    ])
    assert response.status_code == 200
    text = response.text

    # Nothing user-controlled became markup: every <script> tag is ours and carries the nonce.
    assert "<script>alert(1)" not in text
    assert 'onmouseover="alert(1)' not in text
    nonce = NONCE_HEADER_RE.findall(response.headers["content-security-policy"])[0]
    script_tags = re.findall(r"<script\b[^>]*>", text)
    assert script_tags and all(f'nonce="{nonce}"' in tag for tag in script_tags)
    assert set(NONCE_ATTR_RE.findall(text)) == {nonce}

    raw = html.unescape(_pre_block(text, "args"))
    assert "name = <script>alert(1)</script>" in raw  # raw args as received, escaped in the HTML
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in _pre_block(text, "args")
    assert "file = ../../etc/passwd" in raw
    assert "tag = a" in raw and "tag = b" in raw
    assert "password = hunter2" in raw  # args are the unfiltered view
    assert 'attr = " onmouseover="alert(1)' in raw

    filtered = html.unescape(_pre_block(text, "params"))
    lines = dict(line.split(" = ", 1) for line in filtered.strip().splitlines())
    assert lines["name"] == "scriptalert(1)/script"
    assert lines["file"] == "etc/passwd"
    assert lines["page"] == "2"
    assert lines["tag"] == "['a', 'b']"
    assert lines["next"] == ""
    assert lines["bidi"] == "abc"
    assert lines["attr"] == "onmouseover=alert(1)"
    assert "password" not in lines and "bad key" not in lines


def test_home_page_without_query_string(client):
    text = client.get("/").text
    assert "(no query string)" in _pre_block(text, "args")
    assert "(nothing)" in _pre_block(text, "params")


def test_home_page_filtered_params_never_contain_script_urls(client):
    response = client.get("/", params={"a": '"javascript:alert(1)"', "b": "/javascript:alert(2)"})
    filtered = html.unescape(_pre_block(response.text, "params"))
    assert "javascript:" not in filtered.lower()


@pytest.mark.parametrize(("next_param", "expected"), [
    ("/uploads?tab=1", "/uploads?tab=1"),
    ("//evil.example", ""),
    ("https://evil.example/x", ""),
    ("/\\evil.example", ""),
    ("javascript:alert(1)", ""),
])
def test_login_page_only_keeps_local_next_urls(client, next_param, expected):
    response = client.get("/auth/login", params={"next": next_param})
    assert response.status_code == 200
    match = re.search(r'<input type="hidden" name="next" value="([^"]*)">', response.text)
    assert match, "hidden next field missing"
    assert html.unescape(match.group(1)) == expected
