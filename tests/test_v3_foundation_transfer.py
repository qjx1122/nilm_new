"""Diagnostic math and safety contracts; no training/inference in this test file."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from diagnose_v3_foundation_transfer import amplitude, coverage, diagnose


def test_marginal_feature_coverage_includes_constant_columns():
    train = np.array([[0., 1.], [1., 1.], [2., 1.]])
    held = np.array([[1., 1.], [3., 2.]])
    np.testing.assert_allclose(coverage(train, held), [.5, .5])


def test_amplitude_support_is_diagnostic_not_a_gain():
    result = amplitude([0., 1., 2.], [1., 3.])
    assert result['held_above_q95'] == .5
    assert result['held_below_q05'] == 0
    assert result['held_median'] == 2
    assert 'gain' not in result


@pytest.mark.parametrize('train,held', [([], [1]), ([np.nan], [1]), ([1], [np.inf])])
def test_invalid_amplitude_rejected(train, held):
    with pytest.raises(ValueError):
        amplitude(train, held)


@pytest.mark.parametrize('train,held', [(np.ones((2, 1)), np.ones((2, 2))),
                                       (np.ones((2, 1)), np.array([[np.nan]]))])
def test_invalid_features_rejected(train, held):
    with pytest.raises(ValueError):
        coverage(train, held)


def test_missing_private_root_is_not_silently_portable_mode(tmp_path):
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='reference root missing'):
        diagnose(tmp_path / 'missing.zip', out, tmp_path / 'missing')
    assert not out.exists()


def test_existing_output_and_frozen_root_protected(tmp_path):
    with pytest.raises(ValueError, match='output exists'):
        diagnose(tmp_path / 'missing.zip', tmp_path)
    with pytest.raises(ValueError, match='outside frozen'):
        diagnose(tmp_path / 'missing.zip', tmp_path / 'new', tmp_path)


def test_portable_diagnostic_reports_missing_training_evidence(tmp_path):
    import json
    import zipfile
    evidence = Path(__file__).resolve().parents[1] / 'output_tmp/PC-Company/v3_foundation/foundation_evidence.zip'
    if not evidence.is_file():
        pytest.skip('optional uploaded G0/G1 evidence not installed')
    out = tmp_path / 'diagnostic'
    before = evidence.read_bytes()
    diagnose(evidence, out)
    summary = json.loads((out / 'diagnostic_summary.json').read_text())
    assert summary['additional_fits'] == 0
    assert summary['b2_enabled'] is False
    assert summary['deployment_qualified'] is False
    assert summary['private_coverage_status'].startswith('unavailable')
    assert summary['training_prediction_status'].startswith('unavailable')
    assert not (out / 'amplitude_coverage.csv').exists()
    assert evidence.read_bytes() == before
    with zipfile.ZipFile(out / 'transfer_diagnostic.zip') as archive:
        assert 'state_transfer.csv' in archive.namelist()
        assert 'diagnostic_manifest.json' in archive.namelist()
        assert not any(n.endswith(('.npz', '.pkl', '.pt')) for n in archive.namelist())
