
#!/usr/bin/env python3
"""Convierte la trayectoria GT del frame base al frame LiDAR."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    # Cargar trayectoria en formato TUM
    data = np.loadtxt(args.gt, comments='#')

    timestamps = data[:, 0]
    positions_base = data[:, 1:4]
    rotations_base = Rotation.from_quat(data[:, 4:8])

    # Calibracion oficial Oxford Spires
    translation_base_lidar = np.array([0.0, 0.0, 0.124])

    rotation_base_lidar = Rotation.from_quat(
        [0.0, 0.0, 1.0, 0.0]
    )

    # Posicion y orientacion del LiDAR en el frame global
    positions_lidar = (
        positions_base
        + rotations_base.apply(translation_base_lidar)
    )

    rotations_lidar = rotations_base * rotation_base_lidar

    # Guardar trayectoria corregida en formato TUM
    result = np.column_stack([
        timestamps,
        positions_lidar,
        rotations_lidar.as_quat()
    ])

    args.out.parent.mkdir(parents=True, exist_ok=True)

    np.savetxt(
        args.out,
        result,
        fmt='%.9f',
        header='timestamp x y z qx qy qz qw'
    )

    print(f'Trayectoria guardada en: {args.out}')
    print(f'Poses convertidas: {len(result)}')


if __name__ == '__main__':
    main()
