"""Rebuild the two November detail candidates in their released Z-up frames."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial import cKDTree

from experiments.reconstruction.clock_surface_splats import bilinear, camera_project
import trimesh
from experiments.reconstruction.surface_landmarks.sample_mesh import crop_triangles
from experiments.reconstruction.westmount_surface.sample_surface import export, sample_triangles

HERE = Path(__file__).parent
SEED = 20261129


def append_surface(points, normals, extra, extra_normals):
    return np.vstack([points, extra]), np.vstack([normals, extra_normals])


def sampled_sheet(points, normals, xy, z, support, tint, *, continuous=False):
    """Use neighboring stone or basin color to complete a bounded horizontal patch."""
    tree = cKDTree(points[support, :2])
    distance, near = tree.query(xy, k=4)
    keep = distance[:, 0] > .006 * np.ptp(xy[:, 0])
    if continuous:
        keep[:] = True
    local = points[support, 3:][near[keep]].mean(axis=1)
    xy = xy[keep]
    extra = np.column_stack((xy, z[keep], .35 * local + .65 * np.asarray(tint)))
    print('Inferred sheet samples:', len(extra), flush=True)
    return append_surface(points, normals, extra, np.tile([0, 0, 1], (len(extra), 1)))


def visible(x, y, depth, width, height, tolerance):
    # Rasterize a conservative low-resolution depth buffer from this exact camera.
    inside = (depth > 0) & (x >= 1) & (x < width-2) & (y >= 1) & (y < height-2)
    ids = np.flatnonzero(inside)
    factor = min(1., 720 / width)
    ix, iy = (x[ids]*factor).astype(int), (y[ids]*factor).astype(int)
    buffer = np.full((int(height*factor)+2, int(width*factor)+2), np.inf, 'f')
    np.minimum.at(buffer, (iy, ix), depth[ids])
    buffer = cv2.erode(buffer, np.ones((3, 3), 'uint8'))
    return ids[depth[ids] <= buffer[iy, ix] + tolerance]


def pack_budget(points, normals, area, output, normal_sigma):
    # Bound the work-buffer and download cost when switching between landmarks.
    count = min(920_000, len(points))
    chosen = np.random.default_rng(SEED + 1).choice(len(points), count, replace=False)
    export(points[chosen], normals[chosen], area, output, normal_sigma=normal_sigma)


def taj(root, photos, output):
    crop = json.loads((HERE/'taj-region.json').read_text())
    triangles = crop_triangles(PlyData.read(root/'surface.ply'), PlyData.read(root/'fused.ply'), crop, .060)
    points, normals, area = sample_triangles(triangles, 1_250_000, SEED)
    del triangles
    rng = np.random.default_rng(SEED)
    photos_meta = json.loads((photos/'transforms.json').read_text())['frames']
    # Retain only the footprint inside the four observed corner towers.
    xy = rng.uniform([-1.154, -1.225], [1.17, 1.145], (490_000, 2))
    z = .115 + .012*xy[:, 0] - .009*xy[:, 1]
    deck = (points[:, 2] > .07) & (points[:, 2] < .16)
    start_deck = len(points)
    points, normals = sampled_sheet(points, normals, xy, z, deck, np.median(points[deck,3:], axis=0), continuous=True)
    # Repeat an unobstructed patch of the photographed marble paving across the
    # inferred surface. The photo supplies the grain and joints, their layout is approximate.
    paving = next(f for f in photos_meta if Path(f['file_path']).stem == 'train_4_00')
    source = np.asarray(Image.open(photos/paving['file_path']).convert('RGB'))
    patch = points[start_deck:]
    mirror = 1 - np.abs((patch[:,:2]/[.43,.31]) % 2 - 1)
    # Rectify a trapezoid on the floor in the original wide-angle photograph.
    s,t = mirror.T
    u = (.39 + .18*s)*(1-t) + (.32 + .29*s)*t
    v = .77 + .19*t
    patch[:,3:] = bilinear(source,u*(source.shape[1]-1),v*(source.shape[0]-1))/255
    # Join the plane to the surviving edge faces, including small breaks at
    # the two far corners where the original scan has no top-to-side overlap.
    measured_tree = cKDTree(points[:start_deck, :3])
    for axis, limits in enumerate(((-1.154,1.17),(-1.225,1.145))):
        for edge in limits:
            side = rng.uniform([-1.154,-1.225, .006],[1.17,1.145,.134], (16_000,3))
            side[:,axis] = edge
            side[:,2] = np.minimum(side[:,2], .115+.012*side[:,0]-.009*side[:,1])
            near = measured_tree.query(side,workers=2)
            keep = near[0] > .010
            extra = np.column_stack((side[keep], points[near[1][keep],3:]))
            n = np.zeros((len(extra),3)); n[:,axis] = np.sign(edge)
            points,normals = append_surface(points,normals,extra,n)
    area += 2.324*2.37
    # Each minaret has a homologous shaft. Fill only unsupported bands at the
    # two far corners using the corresponding shaft across the platform.
    original = points
    tree = cKDTree(original[:, :3])
    for sign in [-1, 1]:
        src = (original[:,0]*sign > .88) & (original[:,1] > .86) & (original[:,2] > .13)
        dst = (original[:,0]*sign > .88) & (original[:,1] < -.94)
        def axis(mask):
            band = mask & (original[:,2] > .44) & (original[:,2] < .85)
            return np.median(original[band,:2], axis=0)
        extra = original[src].copy()
        extra[:, :2] += axis(dst) - axis(src)
        missing = tree.query(extra[:, :3], distance_upper_bound=.024, workers=2)[0] == np.inf
        points, normals = append_surface(points, normals, extra[missing], normals[:len(original)][src][missing])
        print('Inferred shaft samples:', missing.sum(), flush=True)
    basis = np.array(crop['basis_rows'], 'f')
    pos = points[:,:3].copy()
    pos[:,2] += crop['min'][2]
    world = (pos @ basis + np.asarray(crop['origin'], 'f')).astype('f')
    # Prefer a consistent source on each facade. Triangle normals on the noisy
    # reconstruction can vary within one carved panel and switch lighting per splat.
    outward = points[:,:2].copy() - [0, -.08]
    for sign_x in [-1,1]:
        for sign_y in [-1,1]:
            corner = (points[:,0]*sign_x > .88) & (points[:,1]*sign_y > .86)
            if corner.any():
                outward[corner] = points[corner,:2] - np.median(points[corner,:2],axis=0)
    outward /= np.maximum(np.linalg.norm(outward,axis=1,keepdims=True),1e-6)
    # These daylight frames cover the four elevations without strong color casts.
    sources = {'train_0_03','train_2_21','train_6_21','train_4_00',
               'train_1_13','train_3_09','train_5_13','train_7_07'}
    best = np.zeros(len(points), 'f')
    texture = points[:,3:].copy()
    for frame in photos_meta:
        if Path(frame['file_path']).stem not in sources:
            continue
        x, y, depth, cam = camera_project(world, frame)
        w, h = frame['w'], frame['h']
        ids = visible(x, y, depth, w, h, .021)
        image = np.asarray(Image.open(photos/frame['file_path']).convert('RGB'))
        mask = cv2.imread(str(photos/frame['mask_path']), cv2.IMREAD_GRAYSCALE)
        if image.shape[:2] != (h,w) or mask.shape != (h,w):
            raise ValueError('Training pixels and camera resolution must match')
        ids = ids[mask[y[ids].astype(int),x[ids].astype(int)] > 200]
        camera_local = (cam - crop['origin']) @ basis.T
        rays = camera_local[:2] - points[ids,:2]
        rays /= np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),1e-6)
        facing = np.maximum((outward[ids]*rays).sum(axis=1), .05)
        margin = np.minimum(np.minimum(x[ids],w-x[ids])/w,np.minimum(y[ids],h-y[ids])/h)
        score = facing**3 * np.clip(margin/.06,0,1)
        chosen = score > best[ids]*1.15
        ids = ids[chosen]
        best[ids] = score[chosen]
        texture[ids] = bilinear(image,x[ids],y[ids])/255.
    seen = best > 0
    delta = texture - points[:,3:]
    confidence = np.clip((.62-np.max(np.abs(delta),axis=1))/.24,0,1)
    # Tourists and their shadows move between source photographs. Retain the
    # inferred deck's neighboring stone color throughout that planar patch.
    horizontal = (points[:,2] < .21) & (np.abs(normals[:,2]) > .8)
    confidence[horizontal] = 0
    points[seen,3:] += .90*confidence[seen,None]*delta[seen]
    print('Source photo coverage:', int(seen.sum()), '/', len(points), flush=True)
    pack_budget(points, normals, area, output, normal_sigma=.00022)


def trevi(glb, photo, output):
    batches = []
    scene = trimesh.load_scene(glb, process=False)
    atlas = None
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        image = mesh.visual.material.baseColorTexture
        if atlas is None:
            atlas = np.asarray(image.convert('RGB'))
        elif image.size != (atlas.shape[1], atlas.shape[0]) or not np.array_equal(atlas, np.asarray(image.convert('RGB'))):
            raise ValueError('The Trevi source record expects one shared atlas')
        vertices = trimesh.transform_points(mesh.vertices, transform)[:, [0,2,1]].astype('f')
        vertices[:,1] *= -1
        tri = np.column_stack((vertices,mesh.visual.uv)).astype('f')[mesh.faces]
        xyz = tri[:,:,:3]
        keep = np.all((xyz >= [-14.3,-17,-7.5]) & (xyz <= [15.2,17,17.6]), axis=(1,2))
        keep &= np.linalg.norm(xyz - np.roll(xyz,1,axis=1),axis=2).max(axis=1) <= .85
        batches.append(tri[keep])
    triangles = np.concatenate(batches)
    triangles[:,:,2] += 7.5
    points, normals, area = sample_triangles(triangles, 1_450_000, SEED)
    # Interpolate UV coordinates on the surface before filtering the source photo.
    u, v = np.clip(points[:,3],0,1), np.clip(points[:,4],0,1)
    color = bilinear(atlas, u*(atlas.shape[1]-1.001), (1-v)*(atlas.shape[0]-1.001))
    points = np.column_stack((points[:,:3], color/255)).astype('f')
    # The reflective basin is poorly triangulated. Fit an interior sheet inside
    # the measured front rim and stop before the surrounding plaza.
    rng = np.random.default_rng(SEED)
    xy = rng.uniform([-9.1,-10.3],[1.7,10.3],(200_000,2))
    xy = xy[((xy[:,0]+2.5)/7.2)**2+(xy[:,1]/10.4)**2 < 1]
    basin = (points[:,0]<2) & (points[:,2]>4.05) & (points[:,2]<4.8)
    measured_count = len(points)
    points, normals = sampled_sheet(points,normals,xy,np.full(len(xy),4.40),basin,[.38,.57,.54])
    calib = json.loads((HERE/'trevi-detail-camera.json').read_text())
    matrix = np.array(calib['projection'])
    q = points[:,:3] @ matrix[:,:3].T + matrix[:,3]
    x,y = (q[:,:2]/np.maximum(q[:,2:],.001)).T
    ids = visible(x,y,q[:,2],calib['width'],calib['height'],.020)
    # Exclude the adjacent buildings, spectators and the sky at the silhouette.
    safe = np.array([[92,135],[233,132],[240,85],[308,85],[326,57],[351,30],
        [376,61],[390,84],[465,85],[472,131],[604,134],[602,334],
        [560,347],[506,356],[420,362],[390,382],[300,378],[238,363],
        [172,356],[117,348],[98,338]],np.int32)
    mask = np.zeros((calib['height'],calib['width']),'uint8')
    cv2.fillPoly(mask,[safe],255)
    d = cv2.distanceTransform(mask,cv2.DIST_L2,3)
    weight = np.clip(d[y[ids].astype(int),x[ids].astype(int)]/6,0,.96)
    rgb = np.asarray(Image.open(photo).convert('RGB').resize((4320,round(4320*calib['height']/calib['width'])),Image.Resampling.LANCZOS))
    # The lower strip of the registered photograph contains only basin water.
    # Map its observed texture continuously over the inferred water surface.
    water = points[measured_count:]
    patch_x = 1050 + 400*(water[:,1]/10.4 + 1)
    patch_y = (calib['height']-24)*6 + 5*(water[:,0]+5)
    water[:,3:] = .88*bilinear(rgb,patch_x,patch_y)/255 + .12*water[:,3:]
    color = bilinear(rgb,x[ids]*6,y[ids]*6)/255.
    points[ids,3:] += weight[:,None]*(color-points[ids,3:])
    print('Registered photo samples:', np.count_nonzero(weight), flush=True)
    pack_budget(points,normals,area+180,output,normal_sigma=.0025)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=['taj','trevi'])
    parser.add_argument('source',type=Path)
    parser.add_argument('photos',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    (taj if args.scene=='taj' else trevi)(args.source,args.photos,args.output)
