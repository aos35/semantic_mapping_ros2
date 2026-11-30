#!/usr/bin/env python3
"""Evalúa la geometría de un mapa PLY frente a una referencia PCD, sin ROS."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from eval_trajectory import associate, load_est, load_tum, umeyama


def load_cloud(path):
    import open3d as o3d
    cloud = o3d.io.read_point_cloud(str(path))
    xyz = np.asarray(cloud.points)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if not len(xyz):
        raise ValueError(f'Nube vacía o ilegible: {path}')
    return xyz


def align_map(xyz, est_path, gt_path, max_dt=0.05):
    te, pe = load_est(est_path)
    tg, pg = load_tum(gt_path)
    ie_order, ig_order = np.argsort(te), np.argsort(tg)
    te, pe = te[ie_order], pe[ie_order]
    tg, pg = tg[ig_order], pg[ig_order]
    if len(te) < 3 or len(tg) < 3:
        raise ValueError('Trayectorias demasiado cortas')
    ig, ie = associate(tg, te, max_dt)
    if len(np.unique(ie)) < 3 or np.linalg.matrix_rank(pe[ie] - pe[ie].mean(0)) < 2:
        raise ValueError('Correspondencias insuficientes o trayectoria degenerada')
    R, t = umeyama(pe[ie], pg[ig])
    residual = pe[ie] @ R.T + t - pg[ig]
    return xyz @ R.T + t, {'rotation': R.tolist(), 'translation_m': t.tolist(),
                            'matched_poses': int(len(ig)),
                            'ate_rmse_cm': float(100*np.sqrt(np.mean(np.sum(residual**2, axis=1))))}


def nearest_distances(source, target):
    return cKDTree(target).query(source, k=1, workers=-1)[0]


def summarize(d):
    return {'mean_cm': float(100*d.mean()), 'median_cm': float(100*np.median(d)),
            'rmse_cm': float(100*np.sqrt(np.mean(d**2))),
            'p95_cm': float(100*np.percentile(d, 95))}


def threshold_metrics(accuracy, completeness, thresholds_cm):
    rows = []
    for threshold in thresholds_cm:
        p = float(np.mean(accuracy <= threshold/100))
        r = float(np.mean(completeness <= threshold/100)) if completeness is not None else None
        f = (2*p*r/(p+r) if p+r else 0.0) if r is not None else None
        rows.append({'threshold_cm': threshold, 'precision_pct': 100*p,
                     'recall_pct': None if r is None else 100*r,
                     'f_score_pct': None if f is None else 100*f})
    return rows


def error_figure(xyz, distances, path, color_max_cm):
    # Muestreo únicamente para visualizar; las métricas usan todos los puntos.
    rng = np.random.default_rng(0)
    idx = rng.choice(len(xyz), min(len(xyz), 300000), replace=False)
    idx = idx[np.argsort(xyz[idx, 2])]
    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(xyz[idx, 0], xyz[idx, 1], c=100*distances[idx], s=0.5,
                    cmap='viridis', vmin=0, vmax=color_max_cm, linewidths=0)
    ax.set(aspect='equal', xlabel='X (m)', ylabel='Y (m)')
    fig.colorbar(sc, ax=ax, label='Distancia al vecino más cercano (cm)', extend='max')
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--map', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--est', type=Path, required=True)
    ap.add_argument('--gt', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--thresholds-cm', type=float, nargs='+', default=[10, 20, 30])
    ap.add_argument('--max-dt', type=float, default=0.05)
    ap.add_argument('--color-max-cm', type=float, default=30)
    scope = ap.add_mutually_exclusive_group()
    scope.add_argument('--roi', type=float, nargs=6, metavar=('XMIN','XMAX','YMIN','YMAX','ZMIN','ZMAX'), help='Caja común en el frame de referencia, definida independientemente')
    scope.add_argument('--full-reference', action='store_true', help='Evalúa completitud contra toda la referencia')
    args = ap.parse_args()
    if min(args.thresholds_cm) <= 0 or args.color_max_cm <= 0 or args.max_dt <= 0:
        ap.error('Umbrales y tolerancia deben ser positivos')
    for path in (args.map, args.reference, args.est, args.gt):
        if not path.is_file():
            ap.error(f'No existe: {path}')
    xyz = load_cloud(args.map)
    reference = load_cloud(args.reference)
    xyz, alignment = align_map(xyz, args.est, args.gt, args.max_dt)
    if args.roi:
        bounds = np.asarray(args.roi).reshape(3, 2)
        if np.any(bounds[:,0] >= bounds[:,1]):
            ap.error('Límites de ROI incorrectos')
        def crop(p):
            return p[((p >= bounds[:,0]) & (p <= bounds[:,1])).all(axis=1)]
        xyz, reference = crop(xyz), crop(reference)
    if not len(xyz) or not len(reference):
        ap.error('No hay puntos en una de las nubes evaluadas')
    accuracy = nearest_distances(xyz, reference)
    completeness = nearest_distances(reference, xyz) if args.roi or args.full_reference else None
    rows = threshold_metrics(accuracy, completeness, args.thresholds_cm)
    results = {'map': str(args.map), 'reference': str(args.reference),
               'scope': 'roi' if args.roi else 'full_reference' if args.full_reference else 'accuracy_only',
               'roi': args.roi, 'map_points': len(xyz), 'reference_points': len(reference),
               'alignment': alignment, 'accuracy': summarize(accuracy),
               'completeness': summarize(completeness) if completeness is not None else None,
               'threshold_metrics': rows}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'map_metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    with (args.out/'map_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    error_figure(xyz, accuracy, args.out/'map_error.png', args.color_max_cm)
    if completeness is not None:
        error_figure(reference, completeness, args.out/'completeness_error.png', args.color_max_cm)
    import open3d as o3d
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    colors = plt.get_cmap('viridis')(np.clip(100*accuracy/args.color_max_cm, 0, 1))[:, :3]
    cloud.colors = o3d.utility.Vector3dVector(colors)
    if not o3d.io.write_point_cloud(str(args.out/'map_error.ply'), cloud):
        raise IOError('No se pudo guardar map_error.ply')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
