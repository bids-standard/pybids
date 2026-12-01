"""Test functionality in the db module--mostly related to connection
management."""

import json

import pytest

from bids import BIDSLayout
from bids.layout.db import get_database_file


def test_get_database_file(tmp_path):
    assert get_database_file(None) is None
    new_path = tmp_path / "a_new_subdir"
    assert not new_path.exists()
    db_file = get_database_file(new_path)
    assert db_file == new_path / 'layout_index.sqlite'
    assert new_path.exists()


def test_save_existing_database(tmp_path):
    dataset = tmp_path / 'dataset'
    dataset.mkdir()
    (dataset / 'dataset_description.json').write_text(
        json.dumps({'Name': 'Synthetic', 'BIDSVersion': '1.9.0'})
    )
    subject = dataset / 'sub-01' / 'anat'
    subject.mkdir(parents=True)
    (subject / 'sub-01_T1w.nii.gz').touch()

    index_path = tmp_path / 'index'
    layout = BIDSLayout(dataset, validate=False)
    layout.save(index_path)
    assert BIDSLayout.load(index_path).get_subjects() == ['01']

    with pytest.raises(FileExistsError, match='layout_index.sqlite'):
        layout.save(index_path)
    layout.save(index_path, overwrite=True)
    assert BIDSLayout.load(index_path).get_subjects() == ['01']

    subject = dataset / 'sub-02' / 'anat'
    subject.mkdir(parents=True)
    (subject / 'sub-02_T1w.nii.gz').touch()
    new_layout = BIDSLayout(dataset, validate=False)
    with pytest.raises(FileExistsError, match='layout_index.sqlite'):
        new_layout.save(index_path, replace_connection=False)
    assert BIDSLayout.load(index_path).get_subjects() == ['01']

    new_layout.save(index_path, replace_connection=False, overwrite=True)
    assert new_layout.connection_manager.database_file is None
    assert BIDSLayout.load(index_path).get_subjects() == ['01', '02']
