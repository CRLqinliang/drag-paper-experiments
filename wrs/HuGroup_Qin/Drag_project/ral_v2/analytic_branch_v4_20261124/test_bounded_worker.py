from pathlib import Path
from bounded_worker import command


def test_optimization_has_aggregate_hard_memory_and_swap_limit():
    argv=['--root','/campaign','--request','requests/job.json']
    cmd=command(Path('/campaign'),{'job':{'id':'opt_bottle_x','stage':'optimize'}},argv,123)
    assert cmd[:6]==['systemd-run','--user','--wait','--pipe','--collect','--quiet']
    assert '--property=MemoryMax=30G' in cmd
    assert '--property=MemorySwapMax=1G' in cmd
    assert '--property=OOMPolicy=kill' in cmd
    assert '--slice=drag-analytic-v4-workers.slice' in cmd
    assert cmd[-len(argv):]==argv


def test_non_optimization_keeps_original_worker_and_arguments():
    argv=['--root','/campaign','--request','requests/job.json']
    assert command(Path('/campaign'),{'job':{'id':'audit','stage':'audit'}},argv,123)==[
        '/campaign/worker_launcher.py',*argv]
