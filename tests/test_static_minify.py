"""Static folders (``app/core/static.py``) and automatic JS/CSS minification (``app/core/minify.py``).

Everything that writes files works on ``tmp_path`` folders: either a tiny Starlette app that
mounts :class:`MinifiedStaticFiles` directly, or ``setup_static``/``add_static_folder`` on a
fresh app. The real ``app/static`` folder is only ever read.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles

from app.core import static as static_module
from app.core import templating
from app.core.config import Settings, get_settings
from app.core.minify import (
    AssetMinifier,
    MinifiedStaticFiles,
    has_nested_template_literal,
    is_minifiable,
    minify_css,
    minify_js,
    minify_text,
)
from app.core.static import (
    StaticRegistry,
    add_static_folder,
    normalize_url_prefix,
    parse_static_spec,
    register_mimetypes,
    setup_static,
)

IS_WINDOWS = sys.platform == "win32"
SETTINGS = get_settings()
APP_JS = SETTINGS.STATIC_DIR / "js" / "app.js"
APP_CSS = SETTINGS.STATIC_DIR / "css" / "app.css"
IDENTITY = {"Accept-Encoding": "identity"}  # no gzip: compare raw bytes / lengths


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def static_client(app):
    """Client for the real app without the lifespan (static files need no DB/Redis)."""
    test_client = TestClient(app)
    yield test_client
    test_client.close()


@pytest.fixture
def mini(tmp_path):
    """A temp static folder served by MinifiedStaticFiles at ``/s`` with its own cache."""
    register_mimetypes()
    src, cache = tmp_path / "static", tmp_path / "cache"
    src.mkdir()
    minifier = AssetMinifier(cache)
    mount = MinifiedStaticFiles(directory=src, minifier=minifier, cache_control="public, max-age=60")
    asgi = Starlette(routes=[Mount("/s", mount, name="s")])
    with TestClient(asgi) as test_client:
        yield SimpleNamespace(src=src, cache=cache, minifier=minifier, client=test_client)


@pytest.fixture
def restore_templates(monkeypatch):
    """create_app() re-initialises the global Jinja environment: put the original back."""
    monkeypatch.setattr(templating, "_templates", templating._templates)
    monkeypatch.setattr(templating, "_param_filter", templating._param_filter)


def _cache_files(cache: Path) -> list[str]:
    return sorted(p.name for p in cache.iterdir()) if cache.is_dir() else []


def _bump_mtime(path: Path, seconds: int = 5) -> None:
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + seconds * 1_000_000_000))


# ------------------------------------------------------- the real app.js/css
def test_app_js_is_served_minified_with_safe_headers(static_client):
    source = APP_JS.read_text(encoding="utf-8")
    response = static_client.get("/static/js/app.js")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/javascript")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == f"public, max-age={SETTINGS.STATIC_CACHE_MAX_AGE}"
    body = response.text
    assert len(response.content) < len(source.encode("utf-8"))
    assert body.startswith("/*! app.js")  # the /*! licence comment is kept ...
    assert "// No inline scripts anywhere" not in body  # ... ordinary comments are not
    assert "\n  " not in body  # indentation is gone
    assert body == minify_js(source)


def test_app_css_is_served_minified(static_client):
    source = APP_CSS.read_text(encoding="utf-8")
    response = static_client.get("/static/css/app.css")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/css")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"].startswith("public, max-age=")
    assert len(response.content) < len(source.encode("utf-8"))
    assert response.text.startswith("/*! app.css")
    assert "/* header / footer */" not in response.text
    assert response.text == minify_css(source)
    assert response.text.count("{") == response.text.count("}")


def test_response_bytes_are_the_cached_minified_copy(static_client, app):
    cached = app.state.minifier.get(APP_JS)
    assert cached.parent == SETTINGS.MINIFY_CACHE_DIR
    assert cached.suffix == ".js"  # the MIME type comes from the cached file name

    response = static_client.get("/static/js/app.js", headers=IDENTITY)
    assert response.content == cached.read_bytes()
    assert int(response.headers["content-length"]) == cached.stat().st_size

    head = static_client.head("/static/js/app.js", headers=IDENTITY)
    assert head.status_code == 200 and head.content == b""
    assert head.headers["content-length"] == response.headers["content-length"]


def test_etag_and_conditional_requests_use_the_cached_copy(static_client):
    first = static_client.get("/static/js/app.js", headers=IDENTITY)
    etag, last_modified = first.headers["etag"], first.headers["last-modified"]

    not_modified = static_client.get("/static/js/app.js", headers={"If-None-Match": etag})
    assert not_modified.status_code == 304
    assert not_modified.content == b""
    assert not_modified.headers["etag"] == etag
    assert not_modified.headers["cache-control"].startswith("public, max-age=")

    assert static_client.get("/static/js/app.js", headers={"If-None-Match": '"stale"'}).status_code == 200
    assert static_client.get("/static/js/app.js", headers={"If-Modified-Since": last_modified}).status_code == 304

    # Stock StaticFiles serving the *source* would produce a different validator.
    plain = TestClient(Starlette(routes=[Mount("/static", StaticFiles(directory=SETTINGS.STATIC_DIR))]))
    source_etag = plain.get("/static/js/app.js").headers["etag"]
    assert source_etag != etag


def test_range_request_is_served_from_the_minified_copy(static_client):
    full = static_client.get("/static/js/app.js", headers=IDENTITY)
    partial = static_client.get("/static/js/app.js", headers={**IDENTITY, "Range": "bytes=0-9"})
    assert partial.status_code == 206
    assert partial.headers["content-range"] == f"bytes 0-9/{len(full.content)}"
    assert partial.content == full.content[:10]


def test_static_mount_rejects_unsafe_methods(static_client):
    response = static_client.post("/static/js/app.js")
    assert response.status_code == 405
    assert "GET" in response.headers["allow"]


# -------------------------------------------------------- temp static folder
def test_min_files_are_served_untouched(mini):
    js = b"/* keep   me */\r\nvar  a = 1 ;\r\n"
    css = b"a  {  color : red ;  }\r\n"
    (mini.src / "lib.min.js").write_bytes(js)
    (mini.src / "theme.MIN.css").write_bytes(css)

    js_response = mini.client.get("/s/lib.min.js")
    css_response = mini.client.get("/s/theme.MIN.css")
    assert js_response.status_code == css_response.status_code == 200
    assert js_response.content == js
    assert css_response.content == css
    assert js_response.headers["content-type"].startswith("text/javascript")
    assert _cache_files(mini.cache) == []  # nothing was minified


def test_regular_js_in_temp_folder_is_minified_into_the_cache(mini):
    (mini.src / "sub").mkdir()
    source = b"/*! lic */\n// comment\nfunction  add ( a , b ) {\n  return a + b ;\n}\n"
    (mini.src / "sub" / "plain.js").write_bytes(source)
    response = mini.client.get("/s/sub/plain.js")
    assert response.status_code == 200
    assert response.text == "/*! lic */function add(a,b){return a+b;}"
    assert response.headers["cache-control"] == "public, max-age=60"
    [cached] = _cache_files(mini.cache)
    assert cached.startswith("plain.") and cached.endswith(".js")


def test_editing_a_source_file_produces_a_new_cache_file_and_fresh_content(mini):
    source = mini.src / "app.js"
    source.write_bytes(b"function  first ( ) {\n  return 1 ;\n}\n")
    v1 = mini.client.get("/s/app.js")
    assert v1.text == "function first(){return 1;}"
    assert len(_cache_files(mini.cache)) == 1

    source.write_bytes(b"function  second ( a ) {\n  return a - 2 ;\n}\n")
    _bump_mtime(source)
    v2 = mini.client.get("/s/app.js")
    assert v2.text == "function second(a){return a-2;}"
    assert v2.headers["etag"] != v1.headers["etag"]
    assert len(_cache_files(mini.cache)) == 2  # content-addressed: the old copy is never overwritten

    stats = mini.minifier.prebuild([mini.src])
    assert stats["stale_removed"] == 1
    assert len(_cache_files(mini.cache)) == 1
    assert mini.client.get("/s/app.js").text == "function second(a){return a-2;}"


def test_nested_template_literal_is_served_unminified_and_identical(mini):
    source = b"const html = `<ul>${items.map((i) => `<li>  ${i} // not a comment</li>`).join('')}</ul>`;\n"
    (mini.src / "nested.js").write_bytes(source)
    response = mini.client.get("/s/nested.js")
    assert response.status_code == 200
    assert response.content == source
    assert response.headers["content-type"].startswith("text/javascript")


def test_css_with_spaces_in_quoted_urls_is_served_encoded(mini):
    (mini.src / "u.css").write_text(
        '.a {\n  background: url("img/my file.png") no-repeat;\n  cursor: url( \'cur sor.cur\' ), auto;\n}\n',
        encoding="utf-8",
    )
    body = mini.client.get("/s/u.css").text
    assert 'url("img/my%20file.png")' in body
    assert "url('cur%20sor.cur')" in body
    assert "myfile" not in body and "cursor.cur" not in body  # spaces were not just dropped
    assert body.count("{") == body.count("}") == 1


def test_undecodable_file_falls_back_to_the_original(mini, caplog):
    original = b"var s = '\xff\xfe caf\xe9';\n"  # latin-1 bytes: not valid UTF-8
    (mini.src / "legacy.js").write_bytes(original)
    with caplog.at_level("ERROR", logger="app.core.minify"):
        response = mini.client.get("/s/legacy.js")
    assert response.status_code == 200
    assert response.content == original
    assert any("minification failed" in record.getMessage() for record in caplog.records)


def test_mime_types_of_common_assets(mini):
    for name, expected in {
        "font.woff2": "font/woff2", "pic.webp": "image/webp", "logo.svg": "image/svg+xml",
        "app.js.map": "application/json", "mod.mjs": "text/javascript",
    }.items():
        (mini.src / name).write_bytes(b"x")
        response = mini.client.get(f"/s/{name}")
        assert response.status_code == 200, name
        assert response.headers["content-type"].split(";")[0] == expected, name


# ------------------------------------------------------------------ prebuild
def test_prebuild_counts_skips_and_cleans_stale_entries(tmp_path, caplog):
    src, cache = tmp_path / "src", tmp_path / "cache"
    (src / "sub").mkdir(parents=True)
    (src / ".hidden").mkdir()
    (src / "a.js").write_text("function  a ( ) {  return 1 ; }", encoding="utf-8")
    (src / "b.css").write_text("a  {  color : red ;  }", encoding="utf-8")
    (src / "sub" / "c.mjs").write_text("export  const  c = 1 ;", encoding="utf-8")
    (src / "lib.min.js").write_text("var  x;", encoding="utf-8")
    (src / "notes.txt").write_text("text", encoding="utf-8")
    (src / ".hidden" / "skip.js").write_text("var  hidden ;", encoding="utf-8")
    (src / "bad.js").write_bytes(b"var s = '\xff';")
    cache.mkdir()
    (cache / "old.0123456789abcdef0123.js").write_text("stale", encoding="utf-8")
    # Not named like a cache entry: cleanup must never delete files it did not write.
    (cache / "junk.css").write_text("someone else's file", encoding="utf-8")

    minifier = AssetMinifier(cache)
    with caplog.at_level("ERROR", logger="app.core.minify"):
        stats = minifier.prebuild([src, tmp_path / "does-not-exist"])
    assert stats["files"] == 3  # a.js, b.css, sub/c.mjs
    assert stats["failed"] == 1  # bad.js
    assert stats["bytes_saved"] > 0
    assert stats["stale_removed"] == 1  # only old.<hash>.js
    assert (cache / "junk.css").read_text(encoding="utf-8") == "someone else's file"
    names = [n for n in _cache_files(cache) if n != "junk.css"]
    assert len(names) == 3
    assert {n.split(".")[0] for n in names} == {"a", "b", "c"}
    assert not any(n.startswith(("skip", "lib", "old")) for n in names)
    assert any("could not minify" in r.getMessage() for r in caplog.records)

    again = minifier.prebuild([src])
    assert again["files"] == 3 and again["stale_removed"] == 0

    (cache / "keep-me.js").write_text("x", encoding="utf-8")
    assert minifier.prebuild([src], clean=False)["stale_removed"] == 0
    assert (cache / "keep-me.js").exists()


def test_cache_path_depends_on_content_identity_and_options(tmp_path):
    source = tmp_path / "x.JS"
    source.write_text("var  a;", encoding="utf-8")
    st = source.stat()
    keep = AssetMinifier(tmp_path / "c").cache_path_for(source, st)
    drop = AssetMinifier(tmp_path / "c", keep_license_comments=False).cache_path_for(source, st)
    assert keep != drop
    assert keep.suffix == ".js"  # extension lower-cased, stem kept
    assert keep.name.startswith("x.")
    assert keep == AssetMinifier(tmp_path / "c").cache_path_for(source, st)  # deterministic


def test_license_comments_can_be_dropped():
    assert minify_js("/*! keep */\nvar  a;", keep_license_comments=False) == "var a;"
    assert minify_css("/*! keep */\na { color : red }", keep_license_comments=False) == "a{color:red}"
    assert minify_js("/*! keep */\nvar  a;").startswith("/*! keep */")


# ------------------------------------------------- nested template detection
@pytest.mark.parametrize("js", [
    "const a = `x ${`y`} z`;",
    "h = `<ul>${xs.map(x => `<li>${x}</li>`).join('')}</ul>`;",
    "a = `${ {k: 1}.k + `x` }`;",
    "x = `${ a ? `${ b ? `c` : `d` }` : `e` }`;",
    "x = `${ (() => { return `inner`; })() }`;",
    "x = `${ '}' + `y` }`;",
])
def test_nested_template_literals_are_detected(js):
    assert has_nested_template_literal(js) is True
    assert minify_js(js) == js  # served as-is


@pytest.mark.parametrize("js", [
    "",
    "const a = `x ${y} z`;",
    "a = `${ {k: 1}.k }` + `b`;",
    "a = '`'; b = `${c}`;",
    'a = "`${x}`"; b = `${c}`;',
    "// `x` ${`y`}\na = `${b}`; /* `${`q`}` */",
    "a = `\\${not} \\` ${b}`;",
    "a = `${b}` + `${c}`;",
    "// don't panic\nconst s = `${a}`;",
    "x = `https://example.com/${p}`; y = `${q}`;",
    "function f(a){ return a + '}' + \"{\"; }",
])
def test_plain_code_is_not_a_false_positive(js):
    assert has_nested_template_literal(js) is False


@pytest.mark.parametrize("js", [
    "a = 1; /* never closed",
    "const s = `${a}",  # template literal never closed
    "f(`${ g(`x`) }`)",
])
def test_unsure_input_is_treated_as_nested_which_only_skips_minification(js):
    assert has_nested_template_literal(js) is True
    assert minify_js(js) == js


@pytest.mark.parametrize(("js", "minified"), [
    # Quotes and backticks inside regex literals are not strings / template literals.
    ("const re = /'/; const s = `${a}`;", "const re=/'/;const s=`${a}`;"),
    ("const re = /[\"']/g;\nconst s = `${a}`;", "const re=/[\"']/g;const s=`${a}`;"),
    ("const re = /`/; const s = `x ${a} y`;", "const re=/`/;const s=`x ${a} y`;"),
])
def test_regex_literals_are_understood(js, minified):
    assert has_nested_template_literal(js) is False
    assert minify_js(js) == minified


def test_division_is_not_mistaken_for_a_regex():
    js = "a = b / c; const s = `${`x`}`;"  # "/ c; const s = `${`" is NOT a regex
    assert has_nested_template_literal(js) is True


def test_plain_template_literal_whitespace_survives_minification():
    assert minify_js("const a = `x  ${ y }  z`;\nconst b = 'q  r';") == "const a=`x  ${ y }  z`;const b='q  r';"


def test_regex_literal_with_backtick_does_not_hide_a_nested_template():
    js = "const re = /`/; const s = `${`a  b`}`;"
    assert "`a  b`" in minify_js(js)


@pytest.mark.parametrize(("name", "expected"), [
    ("a.js", True), ("A.JS", True), ("x.mjs", True), ("s.css", True), ("min.js", True),
    ("a.min.js", False), ("a.MIN.css", False), ("jquery.min.custom.js", False),
    ("x.json", False), ("x.txt", False), ("x.js.map", False), ("css", False),
])
def test_is_minifiable(name, expected):
    assert is_minifiable(name) is expected
    assert is_minifiable(Path("some") / "dir" / name) is expected


def test_minify_text_dispatches_on_suffix():
    assert minify_text("var  a ;", ".JS") == "var a;"
    assert minify_text("a  {  b : c }", ".css") == "a{b:c}"
    assert minify_text("keep   as is", ".txt") == "keep   as is"


def test_css_url_encoding_rules():
    css = ('.a{background:url("img/a b.png") , url( \'c d.png\' ), url("data:image/svg+xml;utf8,<svg a=\'b c\'/>")}'
           '.b{background:url(plain.png)}')
    out = minify_css(css)
    assert 'url("img/a%20b.png")' in out
    assert "url('c%20d.png')" in out
    assert "url(\"data:image/svg+xml;utf8,<svg a='b c'/>\")" in out  # data: URLs untouched
    assert "url(plain.png)" in out


# ------------------------------------------------------- hostile request paths
@pytest.mark.parametrize("path", [
    "/static/" + "a" * 300 + ".js",  # > 255 chars: WinError 123 on Windows
    "/static/js/a<b.js",
    "/static/js/a|b.js",
    "/static/js/a*b.js",
    "/static/js/a%3Fb.js",
    '/static/js/a"b.js',
    "/static/js/app.js%00",
    "/static/js/nope.js",
])
def test_windows_hostile_names_are_404_not_500(static_client, path):
    response = static_client.get(path)
    assert response.status_code == 404


@pytest.mark.parametrize("path", [
    "/static/js/app.js::$DATA",  # NTFS default stream alias
    "/static/js/app.js.",  # Win32 strips trailing dots ...
    "/static/js/app.js%20",  # ... and spaces
    "/static/JS/APP.JS",  # case-insensitive file systems
])
def test_os_path_aliases_never_error_or_change_the_representation(static_client, path):
    canonical = static_client.get("/static/js/app.js")
    response = static_client.get(path)
    assert response.status_code in (200, 404)
    if response.status_code == 200:  # Windows resolves the alias to the very same file
        assert response.content == canonical.content
        assert response.headers["content-type"] == canonical.headers["content-type"]


@pytest.mark.parametrize("path", [
    "/static/..%2Fmain.py",
    "/static/..%2F..%2Fmanage.py",
    "/static/%2e%2e/%2e%2e/manage.py",
    "/static/%2e%2e%2f%2e%2e%2fmanage.py",
    "/static/js/..%5C..%5C..%5Cmanage.py",
    "/static/..%252F..%252Fmanage.py",
    "/static/C:%5CWindows%5Cwin.ini",
    "/media/..%2Fmanage.py",
])
def test_traversal_attempts_are_404(static_client, path):
    response = static_client.get(path)
    assert response.status_code == 404
    assert b"build_parser" not in response.content and b"create_app" not in response.content


@pytest.mark.skipif(not IS_WINDOWS, reason="NTFS alternate data streams")
def test_alternate_data_streams_are_not_disclosed(mini):
    target = mini.src / "note.txt"
    target.write_text("public", encoding="utf-8")
    try:
        with open(f"{target}:hidden", "w", encoding="utf-8") as stream:
            stream.write("hidden-stream-content")
    except OSError:
        pytest.skip("file system without alternate data streams")
    assert mini.client.get("/s/note.txt").text == "public"
    response = mini.client.get("/s/note.txt:hidden")
    assert b"hidden-stream-content" not in response.content
    assert response.status_code == 404


# ------------------------------------------------------------ static registry
@pytest.mark.parametrize(("spec", "expected"), [
    ("media", ("media", None, None)),
    ("downloads=/files", ("downloads", "/files", None)),
    ("assets=/assets|D:\\x", ("assets", "/assets", "D:\\x")),
    ("n|rel/path", ("n", None, "rel/path")),
    ("  spaced = /u | some dir ", ("spaced", "/u", "some dir")),
    ("x=", ("x", None, None)),
    ("x|", ("x", None, None)),
    ("n|C:\\odd=name", ("n", None, "C:\\odd=name")),  # '|' is split first: paths may contain '='
])
def test_parse_static_spec(spec, expected):
    assert parse_static_spec(spec) == expected


@pytest.mark.parametrize(("raw", "expected"), [
    ("media", "/media"),
    ("media/", "/media"),
    ("/a/b/", "/a/b"),
    ("\\a\\b", "/a/b"),
    (" /x ", "/x"),
    ("/a/./b", "/a/b"),
    ("/a/../b", "/b"),
    ("/v1.2/x_y-z~", "/v1.2/x_y-z~"),
])
def test_normalize_url_prefix(raw, expected):
    assert normalize_url_prefix(raw) == expected


@pytest.mark.parametrize("raw", ["/", "", "  ", "..", "/..", "../..", "a b", "/x?y", "/x#y", "/%2e%2e",
                                 "/caf\u00e9", "http://cdn.example.com", "/a:b"])
def test_normalize_url_prefix_rejects_weird_values(raw):
    with pytest.raises(ValueError, match="invalid static URL prefix"):
        normalize_url_prefix(raw)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """A registry whose project root (for relative folders) is a temp folder."""
    monkeypatch.setattr(static_module, "BASE_DIR", tmp_path)
    reg = StaticRegistry()
    reg.register("static", tmp_path / "app" / "static", "/static")
    return reg


def test_register_creates_folders_and_resolves_relative_paths(registry, tmp_path, monkeypatch):
    media = registry.register("media")
    assert media.url == "/media" and media.directory == (tmp_path / "media").resolve()
    nested = registry.register("deep", "a/b/c", "files/deep/")
    assert nested.url == "/files/deep" and nested.directory == (tmp_path / "a" / "b" / "c").resolve()
    monkeypatch.setenv("FJB_TEST_STATIC_ROOT", str(tmp_path / "env-root"))
    from_env = registry.register("envdir", "$FJB_TEST_STATIC_ROOT/x")
    assert from_env.directory == (tmp_path / "env-root" / "x").resolve()
    for folder in (media, nested, from_env, registry.get("static")):
        assert folder.directory.is_dir()

    lazy = registry.register("lazy", tmp_path / "not-created", create=False)
    assert not lazy.directory.exists()

    assert registry.urls() == {"static": "/static", "media": "/media", "deep": "/files/deep",
                               "envdir": "/envdir", "lazy": "/lazy"}
    assert "media" in registry and "nope" not in registry
    assert [f.name for f in registry] == ["static", "media", "deep", "envdir", "lazy"]


def test_register_rejects_duplicates_and_bad_names(registry, tmp_path):
    with pytest.raises(ValueError, match="already registered"):
        registry.register("static", tmp_path / "other")
    with pytest.raises(ValueError, match="already used"):
        registry.register("other", tmp_path / "other", "static/")
    for bad in ("1abc", "a b", "a/b", "", "x" * 65, "caf\u00e9", "../up"):
        with pytest.raises(ValueError):
            registry.register(bad, tmp_path / "bad")
    with pytest.raises(KeyError, match="unknown static folder"):
        registry.get("nope")


def test_asset_url_is_versioned_and_traversal_safe(registry, tmp_path):
    static_dir = registry.get("static").directory
    (static_dir / "css").mkdir()
    css = static_dir / "css" / "app.css"
    css.write_text("a{}", encoding="utf-8")
    (tmp_path / "app" / "secret.txt").write_text("outside the static folder", encoding="utf-8")

    url = registry.asset_url("css/app.css")
    assert url.startswith("/static/css/app.css?v=") and len(url.split("?v=")[1]) == 10
    assert registry.asset_url("css/app.css") == url  # stable
    css.write_text("a{color:red}", encoding="utf-8")
    _bump_mtime(css)
    assert registry.asset_url("css/app.css") != url  # cache busting follows the file
    assert registry.asset_url("css/app.css", version=False) == "/static/css/app.css"
    assert registry.asset_url("missing.js") == "/static/missing.js"  # no file -> no version

    for hostile, expected in {
        "../../secret": "/static/secret",
        "../secret.txt": "/static/secret.txt",  # resolved inside the folder: no stamp of the outside file
        "..\\..\\secret.txt": "/static/secret.txt",
        "C:\\Windows\\win.ini": "/static/Windows/win.ini",
        "/etc/passwd": "/static/etc/passwd",
    }.items():
        assert registry.asset_url(hostile) == expected
    assert registry.asset_url("my file?.png") == "/static/my%20file%3F.png"
    assert registry.asset_url("") == "/static/"
    registry.register("media")
    assert registry.asset_url("x.png", folder="media") == "/media/x.png"
    with pytest.raises(KeyError):
        registry.asset_url("x.png", folder="nope")


def test_setup_static_mounts_every_folder(tmp_path):
    settings = Settings(
        STATIC_DIR=str(tmp_path / "st"),
        EXTRA_STATIC_DIRS=[f"media|{tmp_path / 'media'}", f"dl=/files|{tmp_path / 'dl dir'}"],
        STATIC_CACHE_MAX_AGE=120,
    )
    asgi = FastAPI()
    registry = setup_static(asgi, settings, AssetMinifier(tmp_path / "cache"))
    assert registry.urls() == {"static": "/static", "media": "/media", "dl": "/files"}
    assert asgi.state.static is registry
    assert asgi.state.static_cache_control == "public, max-age=120"
    (tmp_path / "dl dir" / "a.js").write_text("var  a = 1 ;", encoding="utf-8")
    (tmp_path / "media" / "pic.txt").write_text("media file", encoding="utf-8")

    test_client = TestClient(asgi)
    js = test_client.get("/files/a.js")
    assert js.status_code == 200 and js.text == "var a=1;"
    assert js.headers["cache-control"] == "public, max-age=120"
    assert test_client.get("/media/pic.txt").text == "media file"
    assert asgi.url_path_for("dl", path="a.js") == "/files/a.js"


def test_setup_static_without_cache_max_age_or_minifier(tmp_path):
    settings = Settings(STATIC_DIR=str(tmp_path / "st"), EXTRA_STATIC_DIRS=[], STATIC_CACHE_MAX_AGE=0)
    asgi = FastAPI()
    setup_static(asgi, settings, None)
    (tmp_path / "st" / "a.js").write_text("var  a = 1 ;", encoding="utf-8")
    response = TestClient(asgi).get("/static/a.js")
    assert response.text == "var  a = 1 ;"  # MINIFY_ENABLED=false -> original
    assert "cache-control" not in response.headers


def test_setup_static_reports_the_bad_entry(tmp_path):
    settings = Settings(STATIC_DIR=str(tmp_path / "st"), EXTRA_STATIC_DIRS=["bad name"])
    with pytest.raises(ValueError, match="EXTRA_STATIC_DIRS entry 'bad name'"):
        setup_static(FastAPI(), settings, None)


def test_add_static_folder_on_a_fresh_app(tmp_path, restore_templates):
    from app.main import create_app

    fresh = create_app(get_settings())
    folder = add_static_folder(fresh, "downloads", tmp_path / "dl", "/downloads/")
    assert folder.url == "/downloads" and (tmp_path / "dl").is_dir()
    (tmp_path / "dl" / "tool.js").write_text("/*! tool */\nfunction  t ( ) { return 42 ; }", encoding="utf-8")

    response = TestClient(fresh).get("/downloads/tool.js")
    assert response.status_code == 200
    assert response.text == "/*! tool */function t(){return 42;}"  # minified by the app's minifier
    assert response.headers["x-content-type-options"] == "nosniff"
    assert fresh.state.static.urls()["downloads"] == "/downloads"
    with pytest.raises(ValueError):
        add_static_folder(fresh, "downloads", tmp_path / "again")


def test_nested_url_prefix_is_rejected_or_reachable(tmp_path):
    settings = Settings(STATIC_DIR=str(tmp_path / "st"), EXTRA_STATIC_DIRS=[])
    asgi = FastAPI()
    setup_static(asgi, settings, None)
    (tmp_path / "vendor").mkdir()
    (tmp_path / "vendor" / "lib.txt").write_text("vendor lib", encoding="utf-8")
    try:
        add_static_folder(asgi, "vendor", tmp_path / "vendor", "/static/vendor")
    except ValueError:
        return  # rejecting the overlapping prefix is an acceptable fix
    response = TestClient(asgi).get("/static/vendor/lib.txt")
    assert response.status_code == 200 and response.text == "vendor lib"


# --------------------------------------------------- the real app's folders
def test_real_app_mounts_static_and_media(app, static_client):
    registry = app.state.static
    assert registry.urls() == {"static": SETTINGS.STATIC_URL, "media": "/media"}
    assert registry.get("media").directory == (static_module.BASE_DIR / "media").resolve()
    assert app.url_path_for("media", path="img/x.png") == "/media/img/x.png"
    response = static_client.get("/media/.gitkeep")
    assert response.status_code == 200
    assert response.headers["x-content-type-options"] == "nosniff"


def test_templates_receive_static_urls(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "<code>static \u2192 /static</code>" in page.text
    assert "<code>media \u2192 /media</code>" in page.text
    assert '/static/css/app.css?v=' in page.text  # {{ static('css/app.css') }} in base.html


def test_cleanup_keeps_temp_files_other_workers_may_still_be_writing(tmp_path):
    """Several workers pre-build at startup: one worker's cleanup must not delete the temp
    file another worker is about to rename into place (only old crash leftovers go)."""
    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    cache.mkdir()
    (src / "a.js").write_text("var  a = 1 ;", encoding="utf-8")
    in_progress = cache / ".a.0123456789abcdef0123.js.4242.1.tmp"
    in_progress.write_text("being written", encoding="utf-8")
    leftover = cache / ".b.0123456789abcdef0123.js.4243.1.tmp"
    leftover.write_text("crashed writer", encoding="utf-8")
    hour_ago = time.time() - 3600
    os.utime(leftover, (hour_ago, hour_ago))

    stats = AssetMinifier(cache).prebuild([src])
    assert in_progress.exists()
    assert not leftover.exists()
    assert stats["stale_removed"] == 1
