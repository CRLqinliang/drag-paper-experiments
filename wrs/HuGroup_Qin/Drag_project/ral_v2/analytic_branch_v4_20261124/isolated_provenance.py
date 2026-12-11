"""Record an honest frozen-source identity when an isolated copy has no Git."""
import subprocess


def fallback_commit(original, source_digest):
    def commit():
        try:
            return original()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return 'source-sha256:' + source_digest
    return commit


def install(root):
    from new_experiment.common import results_io
    from new_experiment.ral_v2.analytic_rerun.common import digest, read
    manifest = read(root/'manifest.json')
    identity = digest({k: manifest.get(k, {})
                       for k in ('code_sha256', 'runtime_sha256')})
    results_io.git_commit_hash = fallback_commit(results_io.git_commit_hash, identity)
    return identity
