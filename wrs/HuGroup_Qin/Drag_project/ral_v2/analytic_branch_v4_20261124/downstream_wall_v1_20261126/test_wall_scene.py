from pathlib import Path
from types import SimpleNamespace
import json
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from wall_scene import affected,fingerprint,install


def job(stage='fig7',oid='pitcher'):
    return {'stage':stage,'args':{'object_id':oid},'id':stage+'_'+oid}


def test_only_changed_downstream_studies_receive_new_identity():
    original=lambda *args:'original-fingerprint'
    for stage in ['labels','train','optimize','expand','ranking','score','timing']:
        assert fingerprint({},job(stage),{},original,'policy')=='original-fingerprint'
    for stage in ['fig7','score_select','downstream']:
        for oid in ['pitcher','bottle','bunny','mug','big_screwer']:
            assert affected(job(stage,oid))
            assert fingerprint({},job(stage,oid),{},original,'policy')!='original-fingerprint'
        for oid in ['big_box','long_bench']:
            assert not affected(job(stage,oid))
            assert fingerprint({},job(stage,oid),{},original,'policy')=='original-fingerprint'


def test_different_scene_policies_cannot_reuse_each_others_results():
    original=lambda *args:'same-trajectory-and-seed'
    assert fingerprint({},job(),{},original,'v1')!=fingerprint({},job(),{},original,'v2')


def test_stage_manifest_namespaces_graph_cache_and_tags_rows(tmp_path,monkeypatch):
    import wall_scene
    from new_experiment.ral_v2.analytic_rerun.common import sha
    from new_experiment.ral_v2.analytic_rerun import studies
    from new_experiment.ral_v2 import run_fig7_cd
    original_manifest={'manifest_hash':'parent','budgets':{'proposals':110}}
    observed={}
    def run(root,m,args,out):
        observed['manifest']=m
        return ['done']
    written=[]
    monkeypatch.setattr(wall_scene,'install_factory',lambda:None)
    monkeypatch.setattr(studies,'fig7',run)
    monkeypatch.setattr(run_fig7_cd,'_write',written.append)
    monkeypatch.setattr(run_fig7_cd,'_init_worker',run_fig7_cd._init_worker)
    (tmp_path/'downstream_wall_amendment.json').write_text(json.dumps({'enabled':True,'adapter_sha256':sha(Path(wall_scene.__file__))}))
    audit=install(tmp_path,job())
    assert studies.fig7(tmp_path,original_manifest,{},tmp_path)==['done']
    assert observed['manifest']['manifest_hash']!='parent'
    assert observed['manifest']['budgets']==original_manifest['budgets']
    assert original_manifest['manifest_hash']=='parent'
    run_fig7_cd._write({'env':'nowall','object_id':'pitcher'})
    assert written[0]['env']=='wall' and written[0]['wall_y']==.88
    assert audit['all_downstream_objects_have_wall']


def test_summary_rejects_old_scene_exports(tmp_path,monkeypatch):
    import wall_scene
    import pytest
    from new_experiment.ral_v2.analytic_rerun.common import sha
    from new_experiment.ral_v2.analytic_rerun import report
    monkeypatch.setattr(report,'summary',lambda *args:None)
    (tmp_path/'downstream_wall_amendment.json').write_text(json.dumps({'enabled':True,'adapter_sha256':sha(Path(wall_scene.__file__))}))
    item=job();item['output']='artifacts/fig7_pitcher'
    (tmp_path/'jobs.json').write_text(json.dumps({item['id']:item}))
    out=tmp_path/item['output'];out.mkdir(parents=True)
    (out/'execution_overlay.json').write_text('{}')
    install(tmp_path,job('summary'))
    with pytest.raises(RuntimeError,match='Missing all-wall provenance'):
        report.summary(tmp_path,{}, {},tmp_path)


def test_score_masks_are_revalidated_without_replacing_candidates(tmp_path,monkeypatch):
    import numpy as np
    from wall_scene import refresh_score_masks
    from new_experiment.ral_v2.analytic_rerun import steps
    from new_experiment.ral_v2.analytic_rerun.common import read
    calls=[]
    def graph(root,m,oid,se2,pos0,rot0,**kwargs):
        calls.append((m['manifest_hash'],oid,kwargs))
        return {'c_star':0,'j_hgdp':0}, {'valid':np.ones((2,80),bool),'drag_valid':np.ones((1,80),bool)}
    monkeypatch.setattr(steps,'graph',graph)
    task={'task_id':'fixed','split':'test','pos0':[0,0,0],'rot0':np.eye(3).tolist(),
          'candidates':[{'candidate_id':'same','se2':[[0,0,0],[1,0,0]],'c_star':1,'mask_npz':'old.npz'}]}
    manifest={'manifest_hash':'new-scene','score_pool':{'pitcher':[task]}}
    out=tmp_path/'artifacts/score_select_pitcher'
    refresh_score_masks(tmp_path,manifest,'pitcher',out)
    measured=read(out/'wall_score_metrics.json')[0]
    assert calls==[('new-scene','pitcher',{'subset':'G10','downstream':True})]
    assert measured['task_id']==task['task_id']
    assert measured['candidates'][0]['se2']==task['candidates'][0]['se2']
    assert measured['candidates'][0]['c_star']==0
    assert task['candidates'][0]['c_star']==1
    assert (tmp_path/measured['candidates'][0]['mask_npz']).is_file()
