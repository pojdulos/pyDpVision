"""Deterministic ownership and failure tests for viewer-local WBOIT handles."""

from types import MethodType, SimpleNamespace

import pytest

from dpVision.gui import gLViewer as module
from dpVision.gui.gLViewer import GLViewer
from dpVision import shaders


class FakeContext:
    def __init__(self, identity):
        self.identity = identity
        self.callbacks = []
        self.aboutToBeDestroyed = SimpleNamespace(connect=self.callbacks.append)


class FakeViewer(SimpleNamespace):
    pass


@pytest.fixture
def harness(monkeypatch):
    context = FakeContext(101)
    state = {"context": context, "next": 10, "calls": [], "fail": None,
             "read": 41, "draw": 42, "texture": 43, "renderbuffer": 44}
    viewer = FakeViewer(_wboit_context=context, _wboit_context_id=101,
                             _wboit_fbo=None, _wboit_accum_tex=None,
                             _wboit_reveal_tex=None, _wboit_depth_rb=None,
                             _wboit_composite_prog=None, _wboit_empty_vao=None,
                             _wboit_accum_loc=None, _wboit_reveal_loc=None,
                             _wboit_w=0, _wboit_h=0)
    for name in ("_wboit_context_matches", "_clear_wboit_handles",
                 "_release_wboit_resources", "_register_wboit_context_cleanup",
                 "_release_wboit_with_current_context", "_init_wboit_resources"):
        setattr(viewer, name, MethodType(getattr(GLViewer, name), viewer))
    viewer.context = lambda: state["context"]
    viewer.defaultFramebufferObject = lambda: 77
    viewer.makeCurrent = lambda: None
    viewer.doneCurrent = lambda: None
    monkeypatch.setattr(module.QOpenGLContext, "currentContext", lambda: state["context"])
    monkeypatch.setattr(module.sip, "isdeleted", lambda _ctx: False)
    monkeypatch.setattr(module.sip, "unwrapinstance", lambda ctx: ctx.identity)

    def record(name, result=None):
        def call(*args, **kwargs):
            state["calls"].append((name, args or tuple(sorted(kwargs.items()))))
            if state["fail"] == name:
                raise RuntimeError(f"forced {name} failure")
            if result == "id":
                state["next"] += 1
                return state["next"]
            return result
        return call

    for name in ("glGenFramebuffers", "glGenTextures", "glGenRenderbuffers",
                 "glGenVertexArrays"):
        monkeypatch.setattr(module, name, record(name, "id"))
    for name in ("glDeleteFramebuffers", "glDeleteTextures", "glDeleteRenderbuffers",
                 "glDeleteVertexArrays", "glDeleteProgram", "glBindFramebuffer",
                 "glBindTexture", "glBindRenderbuffer", "glTexImage2D",
                 "glTexParameteri", "glFramebufferTexture2D", "glRenderbufferStorage",
                 "glFramebufferRenderbuffer"):
        monkeypatch.setattr(module, name, record(name))
    monkeypatch.setattr(module, "glGetUniformLocation", lambda _program, key: 0 if key == 'u_accum' else 1)
    monkeypatch.setattr(module, "glCheckFramebufferStatus", lambda _target: (
        0x8CD6 if state["fail"] == "incomplete" else module.GL_FRAMEBUFFER_COMPLETE))

    def get_integer(key):
        return {module.GL_READ_FRAMEBUFFER_BINDING: state["read"],
                module.GL_DRAW_FRAMEBUFFER_BINDING: state["draw"],
                module.GL_TEXTURE_BINDING_2D: state["texture"],
                module.GL_RENDERBUFFER_BINDING: state["renderbuffer"]}[key]
    monkeypatch.setattr(module, "glGetIntegerv", get_integer)
    monkeypatch.setattr(shaders, "create_program", record("create_program", "id"))
    return viewer, state


def calls(state, name):
    return [args for event, args in state["calls"] if event == name]


def test_initial_reuse_resize_and_idempotent_cleanup(harness):
    viewer, state = harness
    assert viewer._init_wboit_resources(200, 150)
    first_fbo = viewer._wboit_fbo
    first_program = viewer._wboit_composite_prog
    first_vao = viewer._wboit_empty_vao
    assert viewer._init_wboit_resources(200, 150)
    assert len(calls(state, "glGenFramebuffers")) == 1
    assert viewer._init_wboit_resources(300, 225)
    assert viewer._wboit_fbo != first_fbo
    assert viewer._wboit_composite_prog == first_program
    assert viewer._wboit_empty_vao == first_vao
    assert len(calls(state, "create_program")) == 1
    assert len(calls(state, "glGenVertexArrays")) == 1
    assert calls(state, "glDeleteFramebuffers") == [(1, [first_fbo])]
    assert viewer._release_wboit_resources()
    assert viewer._wboit_fbo is None and viewer._wboit_composite_prog is None
    delete_count = len([event for event, _ in state["calls"] if event.startswith("glDelete")])
    assert viewer._release_wboit_resources()
    assert delete_count == len([event for event, _ in state["calls"] if event.startswith("glDelete")])
    assert viewer._init_wboit_resources(300, 225)


@pytest.mark.parametrize("failure", ["create_program", "glGenVertexArrays",
                                    "glGenFramebuffers", "glGenTextures",
                                    "glTexImage2D", "glGenRenderbuffers",
                                    "glRenderbufferStorage", "incomplete"])
def test_partial_failure_cleans_and_retries_with_bindings_restored(harness, failure, capsys):
    viewer, state = harness
    state["fail"] = failure
    assert not viewer._init_wboit_resources(200, 150)
    assert viewer._wboit_fbo is None and viewer._wboit_composite_prog is None
    assert viewer._wboit_empty_vao is None and viewer._wboit_w == 0
    assert "WBOIT unavailable" in capsys.readouterr().out
    assert calls(state, "glBindFramebuffer")[-2:] == [
        (module.GL_READ_FRAMEBUFFER, 41), (module.GL_DRAW_FRAMEBUFFER, 42)]
    assert calls(state, "glBindTexture")[-1] == (module.GL_TEXTURE_2D, 43)
    assert calls(state, "glBindRenderbuffer")[-1] == (module.GL_RENDERBUFFER, 44)
    state["fail"] = None
    assert viewer._init_wboit_resources(200, 150)


@pytest.mark.parametrize("failure", [None, "glTexImage2D"])
@pytest.mark.parametrize("old_target", ["read", "draw"])
def test_resize_does_not_restore_deleted_attachment_bindings(harness, failure, old_target):
    viewer, state = harness
    assert viewer._init_wboit_resources(200, 150)
    old_fbo = viewer._wboit_fbo
    state[old_target] = old_fbo
    state["texture"] = viewer._wboit_reveal_tex
    state["renderbuffer"] = viewer._wboit_depth_rb
    state["calls"].clear()
    state["fail"] = failure
    assert viewer._init_wboit_resources(300, 225) is (failure is None)
    assert calls(state, "glBindFramebuffer")[-2:] == [
        (module.GL_READ_FRAMEBUFFER, 77 if old_target == "read" else 41),
        (module.GL_DRAW_FRAMEBUFFER, 77 if old_target == "draw" else 42)]
    assert calls(state, "glBindTexture")[-1] == (module.GL_TEXTURE_2D, 0)
    assert calls(state, "glBindRenderbuffer")[-1] == (module.GL_RENDERBUFFER, 0)


def test_resize_name_reuse_does_not_rebind_deleted_fbo_or_texture(harness):
    viewer, state = harness
    assert viewer._init_wboit_resources(200, 150)
    old_fbo = viewer._wboit_fbo
    old_accum = viewer._wboit_accum_tex
    state.update(read=old_fbo, draw=old_fbo, texture=old_accum,
                 renderbuffer=viewer._wboit_depth_rb, next=old_fbo - 1)
    state["calls"].clear()
    assert viewer._init_wboit_resources(300, 225)
    assert viewer._wboit_fbo == old_fbo
    assert viewer._wboit_accum_tex == old_accum
    assert calls(state, "glBindFramebuffer")[-2:] == [
        (module.GL_READ_FRAMEBUFFER, 77), (module.GL_DRAW_FRAMEBUFFER, 77)]
    assert calls(state, "glBindTexture")[-1] == (module.GL_TEXTURE_2D, 0)
    assert calls(state, "glBindRenderbuffer")[-1] == (module.GL_RENDERBUFFER, 0)


def test_unrelated_context_cannot_delete_or_reuse_handles(harness):
    viewer, state = harness
    assert viewer._init_wboit_resources(200, 150)
    state["context"] = FakeContext(202)
    before = len(state["calls"])
    assert not viewer._release_wboit_resources()
    assert viewer._wboit_fbo is None and viewer._wboit_composite_prog is None
    assert len(state["calls"]) == before
    assert viewer._init_wboit_resources(200, 150)
    assert viewer._wboit_context_id == 202


def test_context_destruction_clears_handles_and_ignores_old_callback(harness):
    viewer, state = harness
    old_context = state["context"]
    viewer._wboit_context = None
    assert viewer._init_wboit_resources(200, 150)
    state["context"] = FakeContext(202)
    assert viewer._init_wboit_resources(200, 150)
    current_fbo = viewer._wboit_fbo
    old_context.callbacks[0]()
    assert viewer._wboit_fbo == current_fbo
    state["context"].callbacks[0]()
    assert viewer._wboit_fbo is None and viewer._wboit_context_id is None


def test_zero_size_does_not_allocate(harness):
    viewer, state = harness
    assert not viewer._init_wboit_resources(0, 100)
    assert state["calls"] == []


@pytest.mark.parametrize("logical,dpr,physical", [
    ((377, 297), 1.0, (377, 297)),
    ((377, 297), 1.5, (566, 446)),
    ((5, 3), 1.5, (8, 5)),
    ((0, 3), 1.5, (0, 5)),
])
def test_logical_to_framebuffer_pixel_rounding(logical, dpr, physical):
    assert module._framebuffer_pixels(*logical, dpr) == physical


def test_composite_restores_texture_units_and_active_unit(monkeypatch):
    state = {"active": module.GL_TEXTURE1, "textures": {
        module.GL_TEXTURE0: 81, module.GL_TEXTURE1: 82}}
    viewer = FakeViewer(_wboit_composite_prog=91, _wboit_accum_tex=71,
                        _wboit_reveal_tex=72, _wboit_accum_loc=0,
                        _wboit_reveal_loc=1, _wboit_empty_vao=92)

    def get_integer(key):
        return state["active"] if key == module.GL_ACTIVE_TEXTURE else state["textures"][state["active"]]

    def bind_texture(_target, name):
        state["textures"][state["active"]] = name

    monkeypatch.setattr(module, "glGetIntegerv", get_integer)
    monkeypatch.setattr(module, "glActiveTexture", lambda unit: state.update(active=unit))
    monkeypatch.setattr(module, "glBindTexture", bind_texture)
    for name in ("glMatrixMode", "glPushMatrix", "glLoadIdentity", "glUseProgram",
                 "glUniform1i", "glBindVertexArray", "glDrawArrays", "glPopMatrix"):
        monkeypatch.setattr(module, name, lambda *_args: None)
    GLViewer._composite_wboit(viewer)
    assert state == {"active": module.GL_TEXTURE1, "textures": {
        module.GL_TEXTURE0: 81, module.GL_TEXTURE1: 82}}


def test_shader_compile_failure_releases_shader(monkeypatch):
    deleted = []
    monkeypatch.setattr(shaders, "glCreateShader", lambda _kind: 91)
    monkeypatch.setattr(shaders, "glShaderSource", lambda *_args: None)
    monkeypatch.setattr(shaders, "glCompileShader", lambda *_args: None)
    monkeypatch.setattr(shaders, "glGetShaderiv", lambda *_args: False)
    monkeypatch.setattr(shaders, "glGetShaderInfoLog", lambda *_args: b"compile error")
    monkeypatch.setattr(shaders, "glDeleteShader", deleted.append)
    with pytest.raises(RuntimeError, match="compile error"):
        shaders.compile_shader("invalid", shaders.GL_VERTEX_SHADER)
    assert deleted == [91]


def test_program_link_failure_releases_program_and_shaders(monkeypatch):
    deleted = []
    next_shader = iter((91, 92))
    monkeypatch.setattr(shaders, "glCreateProgram", lambda: 90)
    monkeypatch.setattr(shaders, "load_and_compile_shader", lambda *_args: next(next_shader))
    monkeypatch.setattr(shaders, "glAttachShader", lambda *_args: None)
    monkeypatch.setattr(shaders, "glLinkProgram", lambda *_args: None)
    monkeypatch.setattr(shaders, "glGetProgramiv", lambda *_args: False)
    monkeypatch.setattr(shaders, "glGetProgramInfoLog", lambda *_args: b"link error")
    monkeypatch.setattr(shaders, "glDeleteShader", lambda name: deleted.append(("shader", name)))
    monkeypatch.setattr(shaders, "glDeleteProgram", lambda name: deleted.append(("program", name)))
    with pytest.raises(Exception, match="link error"):
        shaders.create_program(vertex_shader_name="vertex", fragment_shader_name="fragment")
    assert deleted == [("program", 90), ("shader", 91), ("shader", 92)]


def test_compile_failure_keeps_original_error_if_delete_fails(monkeypatch):
    monkeypatch.setattr(shaders, "glCreateShader", lambda _kind: 91)
    monkeypatch.setattr(shaders, "glShaderSource", lambda *_args: None)
    monkeypatch.setattr(shaders, "glCompileShader", lambda *_args: None)
    monkeypatch.setattr(shaders, "glGetShaderiv", lambda *_args: False)
    monkeypatch.setattr(shaders, "glGetShaderInfoLog", lambda *_args: b"original compile error")

    def failed_delete(_handle):
        raise RuntimeError("delete error")

    monkeypatch.setattr(shaders, "glDeleteShader", failed_delete)
    with pytest.raises(RuntimeError, match="original compile error") as caught:
        shaders.compile_shader("invalid", shaders.GL_VERTEX_SHADER)
    assert "delete error" in " ".join(caught.value.__notes__)


def test_link_failure_attempts_remaining_shader_cleanup(monkeypatch):
    deleted = []
    next_shader = iter((91, 92))
    monkeypatch.setattr(shaders, "glCreateProgram", lambda: 90)
    monkeypatch.setattr(shaders, "load_and_compile_shader", lambda *_args: next(next_shader))
    monkeypatch.setattr(shaders, "glAttachShader", lambda *_args: None)
    monkeypatch.setattr(shaders, "glLinkProgram", lambda *_args: None)
    monkeypatch.setattr(shaders, "glGetProgramiv", lambda *_args: False)
    monkeypatch.setattr(shaders, "glGetProgramInfoLog", lambda *_args: b"original link error")
    monkeypatch.setattr(shaders, "glDeleteProgram", lambda _name: deleted.append("program"))

    def delete_shader(name):
        deleted.append(name)
        if name == 91:
            raise RuntimeError("first delete failed")

    monkeypatch.setattr(shaders, "glDeleteShader", delete_shader)
    with pytest.raises(Exception, match="original link error") as caught:
        shaders.create_program(vertex_shader_name="vertex", fragment_shader_name="fragment")
    assert deleted == ["program", 91, 92]
    assert "first delete failed" in " ".join(caught.value.__notes__)


@pytest.mark.parametrize("creation", ["shader", "program"])
def test_zero_creation_handle_fails_before_using_handle(monkeypatch, creation):
    if creation == "shader":
        monkeypatch.setattr(shaders, "glCreateShader", lambda _kind: 0)
        with pytest.raises(RuntimeError, match="creation failed"):
            shaders.compile_shader("source", shaders.GL_VERTEX_SHADER)
    else:
        monkeypatch.setattr(shaders, "glCreateProgram", lambda: 0)
        with pytest.raises(RuntimeError, match="creation failed"):
            shaders.create_program(vertex_shader_name="vertex")
