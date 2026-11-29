"""Keep valid MegaScenes tracks shared by the fixed Taj Mahal training photographs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import struct

import numpy as np
import pycolmap


def unpack(stream, format_string):
    format_string = '<' + format_string
    return struct.unpack(format_string, stream.read(struct.calcsize(format_string)))


def read_original_sizes(path):
    sizes = {}
    with path.open('rb') as stream:
        count, = unpack(stream, 'Q')
        for _ in range(count):
            camera_id, model, width, height = unpack(stream, 'iiQQ')
            camera = pycolmap.Camera.create_from_model_id(camera_id, pycolmap.CameraModelId(model), 1.0, width, height)
            stream.seek(8 * len(camera.params), 1)
            sizes[camera_id] = (width, height)
    return sizes


def image_observations(path, names):
    with path.open('rb') as stream:
        count, = unpack(stream, 'Q')
        for _ in range(count):
            _, *_, camera_id = unpack(stream, 'i7di')
            name = bytearray()
            char = stream.read(1)
            while char and char != b'\0':
                name.extend(char)
                char = stream.read(1)
            name = name.decode()
            size, = unpack(stream, 'Q')
            if name in names:
                points = np.fromfile(stream, dtype=[('xy', '<f8', (2,)), ('id', '<i8')], count=size)
                yield name, camera_id, points[points['id'] > 0]
            else:
                stream.seek(24 * size, 1)


def add_valid_points(reconstruction, path, observations):
    with path.open('rb') as stream:
        count, = unpack(stream, 'Q')
        for _ in range(count):
            point_id, x, y, z, r, g, b, _, length = unpack(stream, 'Q3d3BdQ')
            stream.seek(8 * length, 1)
            track_observations = observations.get(point_id, {})
            if len(track_observations) < 2:
                continue
            track = pycolmap.Track()
            for image_id, index in track_observations.items():
                track.add_element(image_id, index)
            reconstruction.add_point3D([x, y, z], track, [r, g, b])


def main(photo_root, model_path, split_path, output):
    manifest = json.loads((photo_root / 'manifest.json').read_text())
    filenames = {Path(frame['file_path']).name for frame in json.loads(split_path.read_text())['frames']}
    selected = {item['source_name']: item['filename'] for item in manifest['photos'] if item['filename'] in filenames}
    if len(selected) != len(filenames):
        raise ValueError('The photo manifest does not account for every training file')

    reconstruction = pycolmap.Reconstruction(photo_root / 'sparse' / '0')
    for image in list(reconstruction.images.values()):
        if image.name not in filenames:
            reconstruction.deregister_frame(image.frame_id)

    (output / 'images').mkdir(exist_ok=True, parents=True)
    (output / 'sparse').mkdir(exist_ok=True)
    camera_sizes = read_original_sizes(model_path / 'cameras.bin')
    observations = defaultdict(dict)
    seen = set()
    for name, camera_id, points in image_observations(model_path / 'images.bin', selected):
        image = reconstruction.find_image_with_name(selected[name])
        camera = reconstruction.camera(image.camera_id)
        scale = np.array([camera.width, camera.height]) / camera_sizes[camera_id]
        xy = points['xy'] * scale
        image.points2D = pycolmap.Point2DList([pycolmap.Point2D(xy=point) for point in xy])
        for index, point_id in enumerate(points['id']):
            observations[int(point_id)][image.image_id] = index
        shutil.copy2(photo_root / 'images' / image.name, output / 'images' / image.name)
        seen.add(name)
    if seen != set(selected):
        raise ValueError(f'Names missing in source cameras: {selected.keys() - seen}')
    add_valid_points(reconstruction, model_path / 'points3D.bin', observations)
    print(reconstruction.summary(), flush=True)
    if reconstruction.num_reg_images() != len(selected) or reconstruction.num_points3D() == 0:
        raise ValueError('No usable track overlap on the fixed training subset')
    reconstruction.write(output / 'sparse')
    (output / 'source-selection.json').write_text(json.dumps(
        [item for item in manifest['photos'] if item['filename'] in filenames], indent=2,
    ) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo_root', type=Path, help='Local Taj photo manifest, renamed image files and slim poses')
    parser.add_argument('model_path', type=Path, help='Original MegaScenes component 0 COLMAP binaries')
    parser.add_argument('split_path', type=Path, help='Fixed training transforms from the earlier calibrated run')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.photo_root, args.model_path, args.split_path, args.output)
