import yaml

from snowblind.data.splits import PAIRS_FILE, load_split_entries

ROOT = PAIRS_FILE.parents[3]
UNPAIRED = "2019_02_27/0004"


def _pairs():
    return yaml.safe_load(PAIRS_FILE.read_text())["pairs"]


def test_no_drive_or_sequence_in_two_splits_or_twice():
    pairs = _pairs()
    cadc = load_split_entries("cadc")
    clear = load_split_entries("cadc_clear")
    seen: dict[str, str] = {}
    for pair in pairs:
        for drive_id in [pair["cadc_drive"], *pair["clear_sequences"]]:
            assert drive_id not in seen, f"{drive_id} appears twice"
            seen[drive_id] = pair["split"]
    assert set(cadc) | set(clear) == set(seen)
    for drive_id, split in seen.items():
        entry = cadc.get(drive_id) or clear[drive_id]
        assert entry["split"] == split
    for clear_id, entry in clear.items():
        assert entry["snowfall_level"] is None and entry["road_snow_cover"] is None
        assert len(entry["paired_drive_ids"]) == 1
        snowy = cadc[entry["paired_drive_ids"][0]]
        assert entry["split"] == snowy["split"]
        assert entry["paired_snowfall_level"] == snowy["snowfall_level"]
        assert entry["paired_road_snow_cover"] == snowy["road_snow_cover"]


def test_no_block_is_split():
    pairs = _pairs()
    block_splits: dict[int, set[str]] = {}
    for pair in pairs:
        block_splits.setdefault(pair["block"], set()).add(pair["split"])
    assert all(len(splits) == 1 for splits in block_splits.values())
    for dataset in ("cadc", "cadc_clear"):
        for pair in pairs:
            ids = [pair["cadc_drive"]] if dataset == "cadc" else pair["clear_sequences"]
            for drive_id in ids:
                assert load_split_entries(dataset)[drive_id]["block"] == pair["block"]


def test_every_sequence_pair_assigned():
    fixture = yaml.safe_load((ROOT / "tests" / "fixtures" / "sequence_pairs.yaml").read_text())
    assigned = {pair["cadc_drive"]: pair["clear_sequences"] for pair in _pairs()}
    assert assigned.pop(UNPAIRED) == []
    assert set(assigned) == set(fixture)
    assert assigned == fixture
