"""Read-only training, feature alignment and independent test audit."""
from pathlib import Path
import gc
import itertools
import json
import re
import time

import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[1]


def metrics(energy, labels, known, h, t):
    from scipy.special import expit
    from sklearn.metrics import average_precision_score, roc_auc_score
    e, y = energy[known].astype(float), labels[known]
    prediction = e < h
    tp = int((prediction & y).sum()); fp = int((prediction & ~y).sum())
    fn = int((~prediction & y).sum()); tn = int((~prediction & ~y).sum())
    out = dict(n=len(y), positive_rate=float(y.mean()), tp=tp, fp=fp, fn=fn, tn=tn,
               precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
               f1=2*tp/max(2*tp+fp+fn, 1), fpr=fp/max(fp+tn, 1))
    if y.any() and not y.all():
        out.update(auroc=float(roc_auc_score(y, -e)), auprc=float(average_precision_score(y, -e)))
    out['gates'] = {}
    for alpha in (1, 32):
        probability = expit(alpha*(h-e)/t)
        nll = np.logaddexp(0, alpha*(e-h)/t)*y + np.logaddexp(0, alpha*(h-e)/t)*(~y)
        confident = probability >= .99
        out['gates'][str(alpha)] = dict(nll=float(nll.mean()), brier=float(np.mean((probability-y)**2)),
            predicted_feasible_99_count=int(confident.sum()),
            incorrect_among_predicted_feasible_99=int((confident & ~y).sum()),
            false_feasible_99_fraction=float((confident & ~y).sum()/max(confident.sum(), 1)))
    return out


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def predict(model, poses, grasps, device):
    import torch
    outputs = []
    with torch.inference_mode():
        for first in range(0, len(poses), 16):
            p = torch.as_tensor(poses[first:first+16], dtype=torch.float32, device=device)
            g = torch.as_tensor(grasps, dtype=torch.float32, device=device)[None].expand(len(p), -1, -1)
            outputs.append(model.forward_dense(p, g).cpu().numpy())
    return np.concatenate(outputs)


def main():
    from new_experiment.ral_v2.analytic_rerun.common import activate, read, save, sha, digest
    activate(ROOT)
    import torch
    torch.set_num_threads(2)
    from family_aware_ebm.utils.checkpoint import build_model_from_checkpoint
    from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
    from family_aware_ebm.data.export_from_dpath import _load_grasp_features
    from new_experiment.ral_v2.objects import get_object
    protocol = read(D/'protocol.json')
    manifest = read(ROOT/'manifest.json')
    results = {'complete': False, 'started_at': time.time(), 'objects': {}, 'errors': [],
               'protocol_sha256': sha(D/'protocol.json'), 'inputs_modified': False}
    device = torch.device('cpu')
    for oid in protocol['objects']:
        started = time.time()
        base = ROOT/f'data/{oid}'
        checkpoint = base/'models/fa/checkpoints/best.pt'
        frozen_sha = sha(checkpoint)
        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
        latest = torch.load(base/'models/fa/checkpoints/latest.pt', map_location='cpu', weights_only=False)
        model, stats = build_model_from_checkpoint(ckpt, device)
        runtime = FamilyAwareRuntime(model, stats, device)
        cfg = __import__('yaml').safe_load((base/'models/fa/train.yaml').read_text())
        historical_cfg = manifest['datasets'][oid]['fa']['train_config']
        parameter_changes = {key: {'historical': historical_cfg.get(key), 'current': cfg.get(key)}
                             for key in ('model', 'optim', 'loss', 'seed') if historical_cfg.get(key) != cfg.get(key)}
        for section, excluded in [('data', {'train_path', 'val_path', 'num_workers'}), ('checkpoint', {'save_dir'})]:
            old = {k:v for k,v in historical_cfg[section].items() if k not in excluded}
            current = {k:v for k,v in cfg[section].items() if k not in excluded}
            if old != current:
                parameter_changes[section] = {'historical': old, 'current': current}
        log = (ROOT/f'artifacts/train_{oid}_fa/stdout.log').read_text()
        epochs = []
        pattern = (r'Epoch\s+(\d+)/(\d+) \| train_loss=([\d.]+) val_loss=([\d.]+).*?'
                   r'val_auprc=([\d.]+)')
        for match in re.finditer(pattern, log):
            ep, total, train_loss, val_loss, ap = match.groups()
            epochs.append(dict(epoch=int(ep), total=int(total), train_loss=float(train_loss), val_loss=float(val_loss), val_auprc=float(ap)))
        cal = ckpt['calibration']; h, t = cal['h_e'], cal['t_e']
        item = {'checkpoint_sha256': frozen_sha, 'branch_convention': ckpt['branch_convention'],
                'best_epoch': ckpt['epoch'], 'latest_epoch': latest['epoch'],
                'configured_epochs': cfg['optim']['epochs'], 'training_curve': epochs,
                'best_val_metrics': ckpt['metrics'], 'parameter_changes_vs_frozen_original': parameter_changes,
                'calibration': {'h_e': h, 't_e': t}, 'datasets': {}, 'evaluation': {}}
        if parameter_changes:
            results['errors'].append(oid+': unexpected training parameter change')
        if len(epochs) != cfg['optim']['epochs'] or latest['epoch'] != cfg['optim']['epochs']:
            results['errors'].append(oid+': incomplete training')
        cells, data = {}, {}
        split_manifest_source = Path(manifest['datasets'][oid]['fa']['source'])/'split_manifest.json'
        source_path = ROOT.parents[1]/split_manifest_source
        region_metadata = read(source_path) if source_path.exists() else {}
        cell_size = region_metadata.get('cell_size_xy', .05)
        item['cell_size_xy'] = cell_size
        for split in ('train', 'val', 'cal', 'test'):
            path = base/f'datasets/fa/{split}.npz'
            z = load(path); data[split] = z
            if split == 'train':
                item['num_training_grasps'] = z['labels'].shape[1]
                if item['num_training_grasps'] < 40:
                    item['evaluation_note'] = 'Only G20 exists in the preserved original training dataset; no G40 evaluation was performed.'
            source = load(ROOT/manifest['datasets'][oid]['fa']['splits'][split]['input'])
            unchanged = {key: np.array_equal(z[key], source[key]) for key in
                         ('p', 'grasps', 'p_mean', 'p_std', 'grasp_mean', 'grasp_std', 'inputs_normalized')}
            stats_equal = all(np.array_equal(np.asarray(ckpt['norm_stats'][key]), z[key])
                              for key in ('p_mean', 'p_std', 'grasp_mean', 'grasp_std'))
            rawp = z['p'].astype(float)
            rawg = z['grasps'].astype(float)
            if bool(z.get('inputs_normalized', False)):
                rawp = rawp*z['p_std']+z['p_mean']; rawg=rawg*z['grasp_std']+z['grasp_mean']
            expected_g = _load_grasp_features(str(get_object(oid).grasp_fps40_path))
            gerror = float(np.max(np.abs(rawg-expected_g)))
            known = z.get('label_mask', np.ones_like(z['labels']))
            positive = z['labels'] & known
            cell_xy = np.floor(rawp[:, :2]/cell_size).astype(np.int64)
            cells[split] = set(map(tuple, cell_xy))
            item['datasets'][split] = {'n': len(z['p']), 'shape': list(z['labels'].shape),
                'positive_rate': float(positive.sum()/known.sum()), 'positive_counts_by_branch': positive.sum((0,1)).tolist(),
                'known_counts_by_branch': known.sum((0,1)).tolist(),
                'grasp_branch_positive_counts': positive.sum(0).tolist(),
                'masked_labels': int((~known).sum()), 'source_feature_arrays_unchanged': unchanged,
                'normalization_matches_checkpoint': stats_equal, 'grasp_feature_max_error': gerror}
            if not all(unchanged.values()) or not stats_equal or gerror > 2e-6:
                results['errors'].append(oid+': '+split+' feature/normalization mismatch')
            if np.any(z['labels'] & ~known):
                results['errors'].append(oid+': masked positive labels')
            del source
        item['cross_split_cell_overlap'] = {a+'__'+b:len(cells[a]&cells[b]) for a,b in itertools.combinations(cells, 2)}
        # Evaluate exact held-out poses without refitting h/t or choosing a checkpoint.
        for split, limit in [('train', 2048), ('cal', 512), ('test', None)]:
            z=data[split]
            ids=np.arange(len(z['p'])) if limit is None else np.sort(np.random.default_rng(20261126).choice(len(z['p']), min(limit,len(z['p'])), replace=False))
            pp=z['p'][ids];gg=z['grasps']
            if not bool(z.get('inputs_normalized', False)):
                pp=(pp-z['p_mean'])/z['p_std'];gg=(gg-z['grasp_mean'])/z['grasp_std']
            energy=predict(model,pp,gg,device)
            labels=z['labels'][ids];known=z.get('label_mask',np.ones_like(z['labels']))[ids]
            subset_results={}
            for k in sorted({20, energy.shape[1]}):
                subset_results['G'+str(k)]=metrics(energy[:,:k], labels[:,:k], known[:,:k], h,t)
            if split=='test':
                subset_results['G20_by_branch']=[metrics(energy[:,:20,b],labels[:,:20,b],known[:,:20,b],h,t) for b in range(8)]
                subset_results['G20_by_grasp']=[metrics(energy[:,g],labels[:,g],known[:,g],h,t) for g in range(20)]
                np.savez_compressed(D/(oid+'_test_predictions.npz'), energy=energy,labels=labels,known=known,source_index=ids)
            if split=='cal':
                rawp=pp*z['p_std']+z['p_mean'];rawg=gg*z['grasp_std']+z['grasp_mean']
                with torch.no_grad():
                    replay=runtime.compute_energies(torch.as_tensor(rawp[:32]),torch.as_tensor(rawg)).cpu().numpy()
                error=np.abs(replay-energy[:32])
                subset_results['raw_inference_vs_dataset_forward']={'max_energy_error':float(error.max()),
                    'mean_energy_error':float(error.mean()),'threshold_disagreements':int(((replay<h)!=(energy[:32]<h)).sum())}
            item['evaluation'][split]={'n_poses':len(ids),'sampling':'all' if limit is None else 'fixed seed 20261126',**subset_results}
            print('EVALUATED',oid,split,len(ids),'G20_F1',subset_results['G20']['f1'],flush=True)
        if sha(checkpoint)!=frozen_sha:
            raise RuntimeError('Checkpoint changed during audit')
        item['elapsed_s']=time.time()-started
        results['objects'][oid]=item
        save(D/'results.json', results)
        print('OBJECT_DONE',oid,item['elapsed_s'],flush=True)
        del model,runtime,ckpt,latest,data,z,energy
        gc.collect()
    results.update(complete=True,finished_at=time.time(),passed=not results['errors'])
    save(D/'results.json',results)
    print('AUDIT_COMPLETE',results['passed'],flush=True)


if __name__ == '__main__':
    main()
