import subprocess
import pytest
from isolated_provenance import fallback_commit


def test_existing_git_identity_retained():
    assert fallback_commit(lambda: 'abc123', 'digest')() == 'abc123'


@pytest.mark.parametrize('error', [subprocess.CalledProcessError(128, ['git']), FileNotFoundError()])
def test_missing_git_uses_explicit_source_identity(error):
    def missing():
        raise error
    assert fallback_commit(missing, 'digest')() == 'source-sha256:digest'


def test_unrelated_error_is_not_hidden():
    def broken():
        raise ValueError('bad data')
    with pytest.raises(ValueError):
        fallback_commit(broken, 'digest')()
