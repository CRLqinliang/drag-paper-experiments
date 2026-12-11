import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scheduler

POLICY={'local_variants':['go'],'local_concurrent_trainers':1,'local_minimum_free_vram_mib':3072}
GPU={'free_mib':9000}

def test_local_accepts_one_go_without_changing_frozen_setup():
    go={'stage':'train','variant':'go'};fa={'stage':'train','variant':'fa'}
    assert scheduler.allowed(go,'local',[],{},GPU,POLICY)
    assert not scheduler.allowed(fa,'local',[],{},GPU,POLICY)
    assert not scheduler.allowed(go,'local',[(go,'local')],{},GPU,POLICY)
    assert not scheduler.allowed(go,'local',[],{},{'free_mib':2000},POLICY)

def test_ssh_keeps_two_trainers_and_timed_work_exclusivity():
    go={'stage':'train','variant':'go'}
    assert scheduler.allowed(go,'a6000',[(go,'local'),(go,'a6000')],{},GPU,POLICY)
    assert not scheduler.allowed(go,'a6000',[(go,'a6000')]*2,{},GPU,POLICY)
    assert not scheduler.allowed(go,'a6000',[],{'running':{'timed':'a6000'}},GPU,POLICY)
