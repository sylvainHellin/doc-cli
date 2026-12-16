"""Engine selection and cloud request construction (offline, no live calls)."""

from __future__ import annotations

import base64
import json

import pytest

from doc_cli.config import Config
from doc_cli.engines import EngineUnavailable, resolve_engine_name
from doc_cli.engines.gemini_engine import GeminiEngine
from doc_cli.engines.mistral_engine import MistralEngine


def test_resolve_explicit():
    cfg = Config()
    assert resolve_engine_name("rapidocr", cfg) == "rapidocr"
    assert resolve_engine_name("gemini", cfg) == "gemini"


def _clear_cloud_keys(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_resolve_auto_linux(monkeypatch):
    _clear_cloud_keys(monkeypatch)
    cfg = Config(default_engine="auto")
    monkeypatch.setattr("platform.system", lambda: "Linux")
    assert resolve_engine_name("auto", cfg) == "rapidocr"


def test_resolve_auto_macos(monkeypatch):
    _clear_cloud_keys(monkeypatch)
    cfg = Config(default_engine="auto")
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    assert resolve_engine_name("auto", cfg) == "glm"


def test_resolve_auto_prefers_mistral(monkeypatch):
    """With MISTRAL_API_KEY set, auto picks mistral over local and gemini."""
    _clear_cloud_keys(monkeypatch)
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-test")
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    monkeypatch.setattr("platform.system", lambda: "Linux")
    assert resolve_engine_name("auto", Config(default_engine="auto")) == "mistral"


def test_resolve_auto_falls_back_to_gemini(monkeypatch):
    """Only GEMINI_API_KEY set: auto picks gemini over the local engine."""
    _clear_cloud_keys(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    monkeypatch.setattr("platform.system", lambda: "Linux")
    assert resolve_engine_name("auto", Config(default_engine="auto")) == "gemini"


def test_resolve_auto_falls_back_to_local(monkeypatch):
    """No cloud key: auto stays on the local platform engine."""
    _clear_cloud_keys(monkeypatch)
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    assert resolve_engine_name("auto", Config(default_engine="auto")) == "glm"


def test_resolve_auto_key_from_config(monkeypatch):
    """A cloud key present only in config (not env) still drives auto."""
    _clear_cloud_keys(monkeypatch)
    cfg = Config(default_engine="auto")
    cfg.raw = {"MISTRAL_API_KEY": "sk-cfg"}
    monkeypatch.setattr("platform.system", lambda: "Linux")
    assert resolve_engine_name("auto", cfg) == "mistral"


def test_resolve_prefer_cloud_false_stays_local(monkeypatch):
    """Server path: cloud keys in env do not override the local engine."""
    _clear_cloud_keys(monkeypatch)
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-test")
    monkeypatch.setattr("platform.system", lambda: "Linux")
    cfg = Config(default_engine="auto")
    assert resolve_engine_name("auto", cfg, prefer_cloud=False) == "rapidocr"


def test_resolve_prefer_cloud_false_honors_config_cloud(monkeypatch):
    """Server path: an explicit cloud default_engine is still honored."""
    _clear_cloud_keys(monkeypatch)
    cfg = Config(default_engine="mistral")
    assert resolve_engine_name("auto", cfg, prefer_cloud=False) == "mistral"


def test_resolve_explicit_overrides_cloud_keys(monkeypatch):
    """An explicit --engine wins even when a cloud key is set."""
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-test")
    monkeypatch.setattr("platform.system", lambda: "Linux")
    assert resolve_engine_name("rapidocr", Config(default_engine="auto")) == "rapidocr"


def test_resolve_auto_config_cloud_default(monkeypatch):
    _clear_cloud_keys(monkeypatch)
    cfg = Config(default_engine="gemini")
    assert resolve_engine_name("auto", cfg) == "gemini"


def test_resolve_unknown():
    with pytest.raises(ValueError):
        resolve_engine_name("nope", Config())


def test_gemini_request(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    eng = GeminiEngine(Config())
    url, headers, body = eng.build_request(b"\x89PNG-bytes", mime="image/png")
    assert url.endswith("models/gemini-3.5-flash-lite:generateContent")
    assert headers["x-goog-api-key"] == "test-key"
    part = body["contents"][0]["parts"][1]["inline_data"]
    assert part["mime_type"] == "image/png"
    assert base64.b64decode(part["data"]) == b"\x89PNG-bytes"


def test_gemini_requires_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(EngineUnavailable):
        GeminiEngine(Config()).check()


def test_gemini_key_from_config(monkeypatch):
    """With no env var, the engine reads the key stored in the config file."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = Config()
    cfg.raw = {"GEMINI_API_KEY": "g-cfg"}
    eng = GeminiEngine(cfg)
    eng.check()  # no raise
    _, headers, _ = eng.build_request(b"png")
    assert headers["x-goog-api-key"] == "g-cfg"


def test_gemini_env_overrides_config(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-env")
    cfg = Config()
    cfg.raw = {"GEMINI_API_KEY": "g-cfg"}
    _, headers, _ = GeminiEngine(cfg).build_request(b"png")
    assert headers["x-goog-api-key"] == "g-env"


def test_gemini_parse_response():
    data = {"candidates": [{"content": {"parts": [{"text": "# Title"}, {"text": " body"}]}}]}
    assert GeminiEngine.parse_response(data) == "# Title body"


def test_mistral_image_request(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-test")
    eng = MistralEngine(Config())
    url, headers, body = eng.build_image_request(b"imgbytes", mime="image/png")
    assert url.endswith("/v1/ocr")
    assert headers["Authorization"] == "Bearer sk-test"
    assert body["model"] == "mistral-ocr-4-1"
    assert body["document"]["type"] == "image_url"
    assert body["document"]["image_url"].startswith("data:image/png;base64,")


def test_mistral_pdf_request(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-test")
    eng = MistralEngine(Config())
    url, headers, body = eng.build_pdf_request(b"%PDF-1.7")
    assert body["document"]["type"] == "document_url"
    assert body["document"]["document_url"].startswith("data:application/pdf;base64,")


def test_mistral_parse_response():
    data = {"pages": [{"markdown": "p1"}, {"markdown": "p2"}]}
    assert MistralEngine.parse_response(data) == ["p1", "p2"]


def test_mistral_requires_key(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(EngineUnavailable):
        MistralEngine(Config()).check()


def test_mistral_key_from_config(monkeypatch):
    """With no env var, the engine reads the key stored in the config file."""
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    cfg = Config()
    cfg.raw = {"MISTRAL_API_KEY": "sk-cfg"}
    eng = MistralEngine(cfg)
    eng.check()  # no raise
    _, headers, _ = eng.build_image_request(b"img")
    assert headers["Authorization"] == "Bearer sk-cfg"


def test_mistral_env_overrides_config(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-env")
    cfg = Config()
    cfg.raw = {"MISTRAL_API_KEY": "sk-cfg"}
    _, headers, _ = MistralEngine(cfg).build_image_request(b"img")
    assert headers["Authorization"] == "Bearer sk-env"


# --- Indra (opt-in local engine) -------------------------------------------


def test_resolve_indra_explicit():
    assert resolve_engine_name("indra", Config()) == "indra"


def test_resolve_auto_never_picks_indra(monkeypatch):
    """indra is opt-in: auto keeps the cloud-then-platform order on every path."""
    _clear_cloud_keys(monkeypatch)
    cfg = Config(default_engine="auto")
    for system in ("Linux", "Darwin"):
        monkeypatch.setattr("platform.system", lambda s=system: s)
        assert resolve_engine_name("auto", cfg) != "indra"
        assert resolve_engine_name("auto", cfg, prefer_cloud=False) != "indra"


def test_resolve_indra_as_config_default(monkeypatch):
    _clear_cloud_keys(monkeypatch)
    assert resolve_engine_name("auto", Config(default_engine="indra")) == "indra"


def test_get_engine_indra():
    from doc_cli.engines import get_engine
    from doc_cli.engines.indra_engine import IndraEngine

    eng = get_engine("indra", Config())
    assert isinstance(eng, IndraEngine)
    assert eng.name == "indra" and eng.structured


def test_indra_missing_package(monkeypatch):
    """Without the [indra] extra, check() raises EngineUnavailable, not ImportError."""
    import sys

    from doc_cli.engines.indra_engine import IndraEngine

    monkeypatch.setitem(sys.modules, "indra_ocr", None)
    with pytest.raises(EngineUnavailable, match="indra"):
        IndraEngine(Config()).check()


class _FakePage:
    def __init__(self, markdown, text="plain"):
        self.markdown = markdown
        self.text = text


class _FakeConverter:
    def __init__(self, pages):
        self.pages = list(pages)
        self.turns: list[bool] = []
        self.shapes: list[tuple] = []

    def ocr(self, gray, turn=True):
        self.turns.append(turn)
        self.shapes.append(gray.shape)
        return self.pages.pop(0)


def _png(w=40, h=20) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, format="PNG")
    return buf.getvalue()


def test_indra_load_options(monkeypatch):
    """The converter loads once, in OCR mode, keeping page headers and footers."""
    indra_ocr = pytest.importorskip("indra_ocr")
    from doc_cli.engines.indra_engine import IndraEngine

    calls = []

    def fake_load(**kwargs):
        calls.append(kwargs)
        return _FakeConverter([_FakePage("# A"), _FakePage("B")])

    monkeypatch.setattr(indra_ocr, "load", fake_load)
    eng = IndraEngine(Config(indra_threads=3))
    eng.ocr([_png()])
    eng.ocr([_png()])
    assert calls == [{"threads": 3, "mode": "ocr", "furniture": True}]


def test_indra_ocr_pages_and_rotation(monkeypatch):
    """Pages map 1:1 to images, no auto-rotation by default, text fallback when no markdown."""
    pytest.importorskip("indra_ocr")
    from doc_cli.engines.indra_engine import IndraEngine

    fake = _FakeConverter([_FakePage("# Title\n\nbody\n"), _FakePage(None, "line 1\nline 2")])
    eng = IndraEngine(Config())
    eng._converter = fake
    result = eng.ocr([_png(40, 20), _png(30, 10)])
    assert result.engine == "indra" and result.structured
    assert result.pages == ["# Title\n\nbody", "line 1\nline 2"]
    assert result.markdown == "# Title\n\nbody\n\nline 1\nline 2"
    assert fake.turns == [False, False]
    assert fake.shapes == [(20, 40), (10, 30)]


def test_indra_auto_rotate_opt_in():
    pytest.importorskip("indra_ocr")
    from doc_cli.engines.indra_engine import IndraEngine

    fake = _FakeConverter([_FakePage("x")])
    eng = IndraEngine(Config(indra_auto_rotate=True))
    eng._converter = fake
    eng.ocr([_png()])
    assert fake.turns == [True]


def test_indra_model_error_is_unavailable(monkeypatch):
    indra_ocr = pytest.importorskip("indra_ocr")
    from doc_cli.engines.indra_engine import IndraEngine

    def boom(**kwargs):
        raise indra_ocr.ModelError("no network")

    monkeypatch.setattr(indra_ocr, "load", boom)
    with pytest.raises(EngineUnavailable, match="no network"):
        IndraEngine(Config()).ocr([_png()])


def test_indra_tiny_variant_load(monkeypatch):
    """indra_variant "tiny" loads Indra Tiny (Apache-2.0 weights) with the same options."""
    indra_ocr = pytest.importorskip("indra_ocr")
    from doc_cli.engines.indra_engine import IndraEngine

    calls = []

    def fake_load(**kwargs):
        calls.append(kwargs)
        return _FakeConverter([_FakePage("x")])

    monkeypatch.setattr(indra_ocr, "load", fake_load)
    IndraEngine(Config(indra_threads=2, indra_variant="tiny")).ocr([_png()])
    assert calls == [{"threads": 2, "mode": "ocr", "furniture": True, "variant": "tiny"}]


def test_indra_tiny_needs_indra_1_3(monkeypatch):
    """An indra-ocr without variants (before 1.3) reports the tiny variant as unavailable."""
    indra_ocr = pytest.importorskip("indra_ocr")
    from doc_cli.engines.indra_engine import IndraEngine

    def old_load(threads=4, mode="auto", furniture=False):
        return _FakeConverter([_FakePage("x")])

    monkeypatch.setattr(indra_ocr, "load", old_load)
    with pytest.raises(EngineUnavailable, match="1.3"):
        IndraEngine(Config(indra_variant="tiny")).ocr([_png()])


def test_indra_tiny_unrelated_type_error_propagates(monkeypatch):
    """A TypeError that is not about the variant keyword is not reported as a version problem."""
    indra_ocr = pytest.importorskip("indra_ocr")
    from doc_cli.engines.indra_engine import IndraEngine

    def broken_load(threads=4, mode="auto", furniture=False, variant="default"):
        raise TypeError("unsupported operand type(s) for +: 'int' and 'str'")

    monkeypatch.setattr(indra_ocr, "load", broken_load)
    with pytest.raises(TypeError, match="unsupported operand"):
        IndraEngine(Config(indra_variant="tiny")).ocr([_png()])
