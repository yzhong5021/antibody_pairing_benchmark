from pathlib import Path

import pytest

from antibody_pairing.archive import import_archive, inventory_archive


def test_import_does_not_guess_archive_layout(tmp_path):
    selection = tmp_path/"selection.csv"
    selection.write_text("dataset,complex_id\n")
    with pytest.raises(FileNotFoundError, match="explicit archive index"):
        import_archive(selection, tmp_path, tmp_path/"manifest.csv")


def test_empty_selection_is_rejected(tmp_path):
    selection = tmp_path/"selection.csv"
    selection.write_text("dataset,complex_id\n")
    (tmp_path/"index.csv").write_text("dataset,complex_id\n")
    with pytest.raises(ValueError, match="selection manifest is empty"):
        import_archive(selection, tmp_path, tmp_path/"manifest.csv")
    assert not (tmp_path/"manifest.csv").exists()


def test_metadata_inventory_does_not_fabricate_identifiers(tmp_path):
    assert inventory_archive(tmp_path) == []
