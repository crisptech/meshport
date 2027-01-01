import numpy as np

from meshport import Animation, Channel, Light, Node, Scene
from meshport.__main__ import main


def test_scene_summary_includes_animation_duration_and_lights(monkeypatch, capsys):
    lamp = Node("Lamp", light=Light("point"))
    scene = Scene([lamp])
    channel = Channel(lamp, "translation", np.array([1., 3.]), np.array([[0., 0., 0.], [1., 0., 0.]]))
    scene.animations = [Animation("slide", [channel])]
    monkeypatch.setattr("meshport.__main__.load", lambda *args, **kwargs: scene)
    assert main(["move.glb"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "animation slide: 2 s, channels: 1" in lines
    assert "lights: 1, skinned nodes: 0" in lines


def test_static_summary_stays_quiet(monkeypatch, capsys):
    monkeypatch.setattr("meshport.__main__.load", lambda *args, **kwargs: Scene([]))
    assert main(["empty.glb"]) == 0
    assert not capsys.readouterr().out
