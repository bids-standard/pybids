"""Tests for bids.reports.report."""
import json
from collections import Counter

import nibabel as nib
import numpy as np
import pytest

from bids import BIDSLayout
from bids.reports import BIDSReport


def test_report_init(testlayout):
    """Report initialization should return a BIDSReport object."""
    report = BIDSReport(testlayout)
    assert isinstance(report, BIDSReport)


def test_report_gen(testlayout):
    """Report generation should return a counter of unique descriptions in the dataset."""
    report = BIDSReport(testlayout)
    descriptions = report.generate()
    assert isinstance(descriptions, Counter)


def test_report_gen_from_files(testlayout):
    """Report generation from file list should return a counter of unique
    descriptions in the dataset.
    """
    report = BIDSReport(testlayout)
    files = testlayout.get(extension=[".nii.gz", ".nii"])
    descriptions = report.generate_from_files(files)
    assert isinstance(descriptions, Counter)


def test_report_subject(testlayout):
    """Generating a report for one subject should only return one subject's
    description (i.e., one pattern with a count of one).
    """
    report = BIDSReport(testlayout)
    descriptions = report.generate(subject="01")
    assert sum(descriptions.values()) == 1


def test_report_session(testlayout):
    """Generating a report for one session should mean that no other sessions
    appear in any of the unique descriptions.
    """
    report = BIDSReport(testlayout)
    descriptions = report.generate(session="01")
    assert "session 02" not in " ".join(descriptions.keys())


def test_report_file_config(testlayout, config_file):
    """Report initialization should take in a config file and use that if provided."""
    report = BIDSReport(testlayout, config=str(config_file))
    descriptions = report.generate()
    assert isinstance(descriptions, Counter)


def test_report_dict_config(testlayout, testconfig):
    """Report initialization should take in a config dict and use that if provided."""
    report = BIDSReport(testlayout, config=testconfig)
    descriptions = report.generate()
    assert isinstance(descriptions, Counter)



@pytest.mark.parametrize(
    ('datatype', 'suffix', 'metadata', 'expected'),
    [
        ('perf', 'asl', {'PostLabelingDelay': [1.2, 1.8], 'BackgroundSuppression': False},
         ('post-labeling delay: 1.2, 1.8 s', 'background suppression: no')),
        ('pet', 'pet', {'TracerName': 'FDG', 'InjectedRadioactivity': 130,
                        'InjectedRadioactivityUnits': 'MBq', 'ModeOfAdministration': 'bolus'},
         ('tracer: FDG', 'injected radioactivity: 130 MBq', 'mode of administration: bolus')),
        ('mrs', 'svs', {'EchoTime': 0.03, 'SpectrometerFrequency': [127.8],
                        'WaterSuppressed': True},
         ('echo time: 0.03 s', 'spectrometer frequency: 127.8 MHz', 'water suppression: yes')),
    ],
)
def test_report_from_modality_specific_metadata(tmp_path, datatype, suffix, metadata, expected):
    (tmp_path / 'dataset_description.json').write_text(
        json.dumps({'Name': 'test', 'BIDSVersion': '1.10.0'})
    )
    directory = tmp_path / 'sub-01' / datatype
    directory.mkdir(parents=True)
    prefix = directory / f'sub-01_{suffix}'
    image = nib.Nifti1Image(np.zeros((2, 2, 2, 3), dtype=np.uint8), np.eye(4))
    image.to_filename(prefix.with_suffix('.nii.gz'))
    prefix.with_suffix('.json').write_text(json.dumps(metadata))
    if datatype == 'pet':
        eeg = tmp_path / 'sub-01' / 'eeg'
        eeg.mkdir()
        (eeg / 'sub-01_task-rest_eeg.edf').touch()

    layout = BIDSLayout(tmp_path, validate=False)
    files = layout.get(extension=['.nii.gz', '.edf'])
    if datatype == 'pet':
        with pytest.warns(UserWarning, match='eeg not yet supported'):
            report = BIDSReport(layout).generate_from_files(files)
    else:
        report = BIDSReport(layout).generate_from_files(files)

    description = report.most_common()[0][0]
    assert all(value in description for value in expected)
    if datatype == 'pet':
        assert 'MRI scanner' not in description
