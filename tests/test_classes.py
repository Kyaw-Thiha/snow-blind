from pathlib import Path

from snowblind.data.classes import IGNORE, internal_class, load_classes

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_every_label_string_maps():
    labels = [
        line.strip()
        for line in (FIXTURES / "label_strings.txt").read_text().splitlines()
        if line.strip()
    ]
    # Full 10-string CADC vocabulary documented in docs/data_layout.md.
    assert len(labels) == 10

    config = load_classes()
    for label in labels:
        mapped = internal_class(label, config)
        assert mapped in config["internal"] or mapped == IGNORE

    assert internal_class("Pedestrian_With_Object", config) == "Pedestrian"
    assert internal_class("Horse_and_Buggy", config) == IGNORE
    assert internal_class("Animals", config) == IGNORE
    assert internal_class("Garbage_Containers_on_Wheels", config) == IGNORE
    assert internal_class("Traffic_Guidance_Objects", config) == IGNORE


def test_target_class_maps_cover_internal_classes():
    config = load_classes()
    for internal in config["internal"]:
        assert internal in config["nuscenes"]
        assert internal in config["argoverse2"]
