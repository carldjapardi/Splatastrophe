"""Transfer exposure-matched façade detail to visible, existing SOG v2 splats."""
import argparse
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from register import load_surface


def residual_map(source, baseline, polygon):
    h, w = baseline.shape[:2]
    a = cv2.resize(source, (w,h), interpolation=cv2.INTER_AREA).astype("f") / 255
    b = baseline.astype("f")/255
    # Local luminance detail is less sensitive than full color to the change
    # in exposure, white balance, and time of day between photographs.
    weights = np.array([.2126,.7152,.0722], "f")
    luma_a, luma_b = a@weights, b@weights
    def band(L):
        return cv2.GaussianBlur(L,(0,0),.7)-cv2.GaussianBlur(L,(0,0),8)
    delta = np.clip(band(luma_a)-band(luma_b), -.18, .18)
    mask = np.zeros((h,w), "uint8")
    poly = np.rint(np.array(polygon)*[w-1,h-1]).astype("int32")
    cv2.fillPoly(mask,[poly],1)
    dist = cv2.distanceTransform(mask,cv2.DIST_L2,5)
    return delta*np.minimum(dist/5,1), mask


def corroborate(xyz, ids, delta, refs_path, renders):
    """Keep corrections supported by a majority of visible training photographs."""
    evidence = []
    for i, f in enumerate(json.loads(Path(refs_path).read_text())):
        reference = np.asarray(Image.open(Path(renders)/f"eval-gt-{i:05d}.png").convert("RGB"))
        render = np.asarray(Image.open(Path(renders)/f"eval-render-{i:05d}.png").convert("RGB"))
        h,w = reference.shape[:2]
        full = [(0,0),(1,0),(1,1),(0,1)]
        target, _ = residual_map(reference,render,full)
        # Downsample the full cloud for the visibility estimate; use every
        # candidate center for the detail sample itself.
        indices = np.r_[np.arange(0,len(xyz),4),ids]
        pose=np.array(f["transform_matrix"],"f")
        q=(xyz[indices]-pose[:3,3])@pose[:3,:3]
        z=-q[:,2]
        uv=q[:,:2]/np.maximum(z[:,None],.01)
        uv[:,1]*=-1
        r2=np.minimum((uv**2).sum(axis=1),100)
        radial=1+f.get("k1",0)*r2+f.get("k2",0)*r2**2+f.get("k3",0)*r2**3
        xy=np.rint(uv*radial[:,None]*[f["fl_x"],f["fl_y"]]+[f["cx"],f["cy"]]).astype(int)
        x,y=xy.T
        valid=(z>.05)&(x>=0)&(x<w)&(y>=0)&(y<h)
        j=np.flatnonzero(valid)
        depth=np.full((h,w),np.inf,"f")
        np.minimum.at(depth,(y[j],x[j]),z[j])
        # A local minimum rejects newly exposed pixels on folded or occluded
        # surfaces. Skip masked-out background and extreme silhouette samples.
        depth=cv2.erode(depth,np.ones((3,3),"uint8"))
        j=np.flatnonzero(valid[-len(ids):])
        x,y,z=x[-len(ids):][j],y[-len(ids):][j],z[-len(ids):][j]
        vis=(z<depth[y,x]+.055)&(reference[y,x].max(axis=1)>28)&(render[y,x].max(axis=1)>28)
        vote=np.full(len(ids),np.nan,"f")
        vote[j[vis]]=target[y[vis],x[vis]]
        evidence.append(vote)
    evidence=np.array(evidence)
    num=np.isfinite(evidence).sum(axis=0)
    # Quantiles include the sign, so contradictory data reduce the new signal.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        consensus=np.nanquantile(evidence*np.sign(delta),.35,axis=0)
    return np.where(num>=3,np.sign(delta)*np.minimum(abs(delta),np.maximum(0,np.nan_to_num(consensus))),0)


def refine(asset, recipe, output):
    xyz, alpha = load_surface(asset)
    with zipfile.ZipFile(asset) as old, zipfile.ZipFile(output,"w") as new:
        sh0 = json.loads(old.read("meta.json"))["sh0"]
        table_name = sh0["files"][0]
        table = np.array(Image.open(io.BytesIO(old.read(table_name))).convert("RGBA"))
        records = table.reshape(-1,4)[:len(xyz)]
        book = np.array(sh0["codebook"], "f")
        bounds = (book[1:]+book[:-1])/2
        stats = []
        for patch in json.loads(recipe.read_text()):
            info = json.loads(Path(patch["camera"]).read_text())
            reference = np.array(Image.open(patch["photo"]).convert("RGB"))
            before = np.array(Image.open(patch["baseline"]).convert("RGB"))
            residual,mask = residual_map(reference,before,patch["polygon"])
            h,w = mask.shape
            K = np.array(info["K"])
            pose = cv2.Rodrigues(np.array(info["rvec"]))[0]
            view = xyz @ pose.T + info["tvec"]
            z = view[:,2]
            uv = view[:,:2]/np.maximum(z[:,None],.01)
            uv = (uv*[K[0,0],K[1,1]]+[K[0,2]+.5,K[1,2]+.5])*[w/info["image_size"][0],h/info["image_size"][1]]-.5
            x,y = np.rint(uv).astype(int).T
            ok=(alpha>12)&(z>.03)&(x>=0)&(x<w)&(y>=0)&(y<h)
            ids=np.flatnonzero(ok)
            depth=np.full((h,w),np.inf,"f")
            np.minimum.at(depth,(y[ids],x[ids]),z[ids])
            nearest=distance_transform_edt(~np.isfinite(depth),return_distances=False,return_indices=True)
            depth=cv2.medianBlur(depth[tuple(nearest)],5)
            visible=(z[ids]<=depth[y[ids],x[ids]]+patch.get("depth_tolerance",.045))&(mask[y[ids],x[ids]]>0)
            if "bounds" in patch:
                low, high = patch["bounds"]
                visible &= np.all((xyz[ids]>=low)&(xyz[ids]<=high),axis=1)
            ids=ids[visible]
            delta=residual[y[ids],x[ids]]
            if "support" in patch:
                delta=corroborate(xyz,ids,delta,*patch["support"])
            delta=delta*patch["strength"]/.28209479177387814
            prior=records[ids,:3]
            correction=delta[:,None]
            if patch.get("color_strength",0):
                # A low-pass RGB residual restores a consistent masonry cast.
                sample=cv2.resize(reference,(w,h),interpolation=cv2.INTER_AREA).astype("f")/255
                broad=cv2.GaussianBlur(sample-before.astype("f")/255,(0,0),6)
                fade=np.minimum(cv2.distanceTransform(mask,cv2.DIST_L2,5)/5,1)
                color=np.clip(broad[y[ids],x[ids]],-.13,.13)*fade[y[ids],x[ids],None]
                correction=correction+patch["color_strength"]*color/.28209479177387814
            revised=np.searchsorted(bounds,book[prior]+correction).astype("uint8")
            records[ids,:3]=revised
            stats.append(dict(photo=info["source"],covered=len(ids),changed=int(np.any(prior!=revised,axis=1).sum())))
        for item in old.infolist():
            data=old.read(item)
            if item.filename==table_name:
                stream=io.BytesIO()
                Image.fromarray(table).save(stream,format="WEBP",lossless=True,exact=True)
                data=stream.getvalue()
            new.writestr(item,data)
    print(json.dumps(stats))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("asset","recipe","output"): p.add_argument(name,type=Path)
    refine(**vars(p.parse_args()))
