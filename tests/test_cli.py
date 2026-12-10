"""CLI: classes, demo, predict, error handling."""

import json

import pytest

from crop_disease_detector.cli import main
from crop_disease_detector.synthetic import CLASSES, generate_leaf_image


def test_classes_command(capsys):
    assert main(["classes"]) == 0
    out = capsys.readouterr().out
    for class_name in CLASSES:
        assert class_name in out


@pytest.mark.parametrize("class_name", CLASSES)
def test_demo_command(capsys, class_name):
    assert main(["demo", "--class", class_name, "--seed", "555"]) == 0
    out = capsys.readouterr().out
    assert f"True class : {class_name}" in out
    assert "Confidence" in out
    assert "Roman Urdu" in out


def test_demo_json_output(capsys):
    assert main(["demo", "--class", "blight", "--seed", "555", "--json"]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out[out.index("{"):])
    assert payload["predicted_class"] == "blight"
    assert set(payload["scores"]) == set(CLASSES)


def test_demo_save_image(tmp_path, capsys):
    target = tmp_path / "sample.png"
    assert main(["demo", "--class", "healthy", "--save", str(target)]) == 0
    assert target.is_file()
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_predict_command(tmp_path, capsys):
    path = tmp_path / "leaf.png"
    generate_leaf_image("yellowing", seed=555).save(path)
    assert main(["predict", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Yellowing" in out


def test_predict_missing_file(tmp_path, capsys):
    assert main(["predict", str(tmp_path / "nope.png")]) == 2
    assert "not found" in capsys.readouterr().err


def test_predict_invalid_image(tmp_path, capsys):
    path = tmp_path / "leaf.png"
    path.write_bytes(b"not an image")
    assert main(["predict", str(path)]) == 2
