"""Install the reviewed local surface exports in a built playground."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def stage(dist, exports):
    catalog_path = dist / 'catalog.json'
    catalog = json.loads(catalog_path.read_text())
    settings = json.loads(Path(__file__).with_name('review-catalog.json').read_text())
    entries = {entry['id']: entry for entry in catalog['buildings']}
    if not settings.keys() <= entries.keys():
        raise ValueError('Build the playground with the full landmark catalog before staging')
    for scene, spec in settings.items():
        source = exports / scene / 'filled.sog'
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
        name = f'{scene}-surface-{digest}.sog'
        target = dist / 'models' / name
        if not target.exists():
            partial = target.with_suffix('.sog.tmp')
            shutil.copyfile(source, partial)
            partial.replace(target)
        entry = entries[scene]
        entry.update(spec, asset=f'models/{name}')
        # The surface pilot and old trained splat can have different origins.
        # Let the viewer compute the quake base from the current surface bounds.
        entry.pop('motion', None)
    staged = catalog_path.with_suffix('.json.tmp')
    staged.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + '\n')
    staged.replace(catalog_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dist', type=Path, help='Playground production build directory')
    parser.add_argument('exports', type=Path, help='Local surface outputs grouped by landmark ID')
    args = parser.parse_args()
    stage(args.dist, args.exports)
