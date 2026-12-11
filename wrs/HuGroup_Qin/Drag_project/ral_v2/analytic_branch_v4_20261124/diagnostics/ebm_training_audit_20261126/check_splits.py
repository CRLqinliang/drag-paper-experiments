"""Check exact feature duplication and robust pose-region separation.

Raw grid overlaps after denormalization can be caused by float roundoff at
grid boundaries. Report those separately from interior-cell overlaps.
"""
from pathlib import Path
import itertools
import json
import numpy as np

D=Path(__file__).resolve().parent
ROOT=D.parents[1]


def main():
    result={'complete':False,'objects':{},'boundary_tolerance_m':1e-5}
    for oid in json.loads((D/'protocol.json').read_text())['objects']:
        arrays={};cells={};all_cells={};info={}
        for split in ('train','val','cal','test'):
            with np.load(ROOT/f'data/{oid}/datasets/fa/{split}.npz') as z:
                p=np.asarray(z['p']);raw=p.astype(float)
                if bool(z['inputs_normalized']):raw=raw*z['p_std']+z['p_mean']
                q=raw[:,:2]/.05;boundary=np.any(np.abs(q-np.round(q))<=1e-5/.05,axis=1)
                keys=np.ascontiguousarray(p).view(np.dtype((np.void,p.shape[1]*p.dtype.itemsize))).reshape(-1)
                unique,inv,counts=np.unique(keys,return_inverse=True,return_counts=True)
                conflicting=0
                if np.any(counts>1):
                    labels=z['labels'];known=z['label_mask']
                    for group in np.flatnonzero(counts>1):
                        idx=np.flatnonzero(inv==group)
                        pos=(labels[idx]&known[idx]).any(0)
                        neg=(~labels[idx]&known[idx]).any(0)
                        conflicting+=int((pos&neg).any())
                arrays[split]=unique
                cell=np.floor(q).astype(int)
                all_cells[split]=set(map(tuple,cell));cells[split]=set(map(tuple,cell[~boundary]))
                info[split]={'n':len(p),'exact_duplicate_rows':int(len(p)-len(unique)),
                             'duplicate_feature_groups_with_conflicting_known_labels':conflicting,
                             'rows_within_10um_of_grid_boundary':int(boundary.sum())}
        result['objects'][oid]={'splits':info,
            'cross_split_identical_feature_rows':{a+'__'+b:int(len(np.intersect1d(arrays[a],arrays[b]))) for a,b in itertools.combinations(arrays,2)},
            'raw_denormalized_cell_overlaps':{a+'__'+b:len(all_cells[a]&all_cells[b]) for a,b in itertools.combinations(arrays,2)},
            'interior_cell_overlaps':{a+'__'+b:len(cells[a]&cells[b]) for a,b in itertools.combinations(arrays,2)}}
        print('SPLITS',oid,result['objects'][oid]['cross_split_identical_feature_rows'],result['objects'][oid]['interior_cell_overlaps'],flush=True)
    result['complete']=True
    result['passed']=all(not any(o['cross_split_identical_feature_rows'].values()) and not any(o['interior_cell_overlaps'].values())
                         and not any(s['duplicate_feature_groups_with_conflicting_known_labels'] for s in o['splits'].values())
                         for o in result['objects'].values())
    (D/'splits.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':main()
