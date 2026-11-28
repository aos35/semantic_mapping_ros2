#!/usr/bin/env python3
"""Genera una vista en planta y una tabla a partir de tres ejecuciones."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from eval_trajectory import associate, load_est, load_tum, umeyama

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'semantic_mapping'))
from semantic_mapping.labels import CLASSES, IGNORE


ES = {
    'road': 'calzada', 'sidewalk': 'acera', 'building': 'edificio',
    'wall': 'muro', 'fence': 'valla', 'pole': 'poste',
    'traffic light': 'semáforo', 'traffic sign': 'señal', 'vegetation': 'vegetación',
    'terrain': 'terreno', 'sky': 'cielo', 'person': 'persona', 'rider': 'ciclista',
    'car': 'coche', 'truck': 'camión', 'bus': 'autobús', 'train': 'tren',
    'motorcycle': 'moto', 'bicycle': 'bicicleta', 'unlabeled': 'sin etiqueta',
}


def read_map(folder):
    with (folder / 'semantic_map.ply').open('rb') as stream:
        header = []
        for line in stream:
            header.append(line.decode('ascii').strip())
            if header[-1] == 'end_header':
                break
        if 'format binary_little_endian 1.0' not in header or header[-1] != 'end_header':
            raise ValueError(f'Formato PLY no compatible en {folder}')
        count = int(next(line.split()[2] for line in header if line.startswith('element vertex ')))
        types = {'float': '<f4', 'uchar': 'u1'}
        fields = []
        for line in header:
            if line.startswith('property '):
                _, kind, name = line.split()
                fields.append((name, types[kind]))
        data = np.fromfile(stream, dtype=np.dtype(fields), count=count)
    if not count or len(data) != count:
        raise ValueError(f'El mapa de {folder} está vacío o incompleto.')
    xyz = np.column_stack([data[axis] for axis in ('x', 'y', 'z')])
    rgb = np.column_stack([data[axis] for axis in ('red', 'green', 'blue')])
    return xyz, rgb, data['label']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segformer', type=Path, required=True)
    parser.add_argument('--yolo', type=Path, required=True)
    parser.add_argument('--sam3', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('output/comparativa'))
    parser.add_argument('--gt', type=Path, help='Referencia hba-tum.txt para nivelar como en la memoria')
    args = parser.parse_args()
    runs = [('SegFormer-B2', args.segformer), ('YOLO11-seg', args.yolo), ('SAM 3', args.sam3)]
    rotation, translation = np.eye(3), np.zeros(3)
    if args.gt:
        gt_t, gt_xyz = load_tum(args.gt)
        est_t, est_xyz = load_est(args.segformer / 'trajectory.csv')
        i_gt, i_est = associate(gt_t, est_t, 0.05)
        if len(i_gt) < 3:
            parser.error('La trayectoria de referencia no coincide con esta grabación.')
        rotation, translation = umeyama(est_xyz[i_est], gt_xyz[i_gt])

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharex=True, sharey=True)
    rows = []
    legend = {}
    for ax, (name, folder) in zip(axes, runs):
        xyz, rgb, labels = read_map(folder)
        xyz = xyz @ rotation.T + translation
        stats = json.loads((folder / 'stats.json').read_text())
        perf = json.loads((folder / 'segmentation_stats.json').read_text())
        count = stats['voxels_per_class']
        if not perf['images']:
            parser.error(f'{name} no procesó ninguna imagen. Revisa su registro.')
        if not rows:
            xlim = np.percentile(xyz[:, 0], [0.5, 99.5]) + [-3, 3]
            ylim = np.percentile(xyz[:, 1], [0.5, 99.5]) + [-3, 3]
        # Limita el número de puntos por clase y conserva las clases poco frecuentes.
        rng = np.random.default_rng(0)
        sample = []
        for code in np.unique(labels):
            index = np.flatnonzero(labels == code)
            sample.append(rng.choice(index, min(len(index), 60_000), replace=False))
        index = np.concatenate(sample)
        order = index[np.lexsort((xyz[index, 2], labels[index] != IGNORE))]
        colors = rgb[order].copy()
        colors[labels[order] == IGNORE] = 199
        ax.scatter(xyz[order, 0], xyz[order, 1], c=colors / 255.0,
                   s=0.35, lw=0, rasterized=True)
        ax.set(xlim=xlim, ylim=ylim, aspect='equal', xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
        percent = 100 * stats['labeled_ratio']
        ax.set_title(f'{name}\n{percent:.1f} % de vóxeles etiquetados', fontsize=10)
        # Las etiquetas de cada PLY conservan el orden de Cityscapes.
        for code in np.unique(labels):
            class_name = 'unlabeled' if code == IGNORE else CLASSES[code]
            legend[class_name] = (np.full(3, 199) if code == IGNORE else rgb[labels == code][0]) / 255.0
        rows.append({
            'Modelo': name, 'Vóxeles totales': stats['voxels'],
            'Vóxeles etiquetados (%)': f'{percent:.2f}',
            'Clases presentes': sum(key != 'unlabeled' for key in count),
            'Vóxeles de coche': count.get('car', 0),
            'Vóxeles de clase tren': count.get('train', 0),
            'Imágenes procesadas': perf['images'],
            'Imágenes/s de procesamiento': f"{perf['images_per_second_processing']:.2f}",
            'Barridos integrados': stats['scans_integrated'],
        })

    fig.legend(handles=[Patch(color=color, label=ES[name]) for name, color in legend.items()],
               loc='lower center', ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.18, 1, 1))
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / 'comparativa_mapas.pdf', dpi=250)
    fig.savefig(args.out / 'comparativa_mapas.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    with (args.out / 'comparativa_metricas.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
