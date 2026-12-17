import time 
import numpy as np 
from cyscan.stages.geometry.fusion import FusionSettings, fuuse_depth_maps, mesh_summary

W,H=160,120
K=np.array([[140.0,0,79.5],[0,140.0,59.5],[0,0,1.0]])
LOWER,UPPER = np.array([-0.15,-0.10,0.0]), np.array([0.15,0.10,0.40])
TRUE = UPPER-LOWER
CONFIGS = [
    (0.005,0.010),(0.005,0.015),
    (0.005,0.020),(0.005,0.030),
    (0.0025,0.005),(0.0025,0.010),
    (0.0025,0.020)
    ]

def look_at(centre,target,up=(0,0,1.0)):
    centre = np.array(centre,float)
    forward = np.array(target,float)-centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward,up)
    right /= np.linalg.norm(right)
    down = np.cross(forward,right)
    rotation = np.stack([right,down,forward])
    pose = np.eye(4)
    pose[:3,:3] = rotation
    pose[:3,3] = -rotation @ centre
    return pose

def render_box(pose):
    u = np.arange(W)[None,:]
    v = np.arange(H)[:,None]
    rays = np.stack([np.broadcast_to((u-K[0,2]) / K[0,0],(H,W)),
                     np.broadcast_to((v-K[1,2]) / K[1,1],(H,W)),
                     np.ones((H,W))],axis=-1)
    rotation,translation  = pose[:3,:3], pose[:3,3]
    origin = -rotation.T @ translation
    direction = rays @ rotation
    safe =np.where(np.abs(direction)<1e-12,1e-12,direction)
    t1,t2 = (LOWER-origin)/safe, (UPPER - origin)/safe
    near = np.minimum(t1,t2).max(axis=-1)
    far = np.maximum(t1,t2).min(axis=-1)
    return np.where((far>=near) & (near > 0),near,0.0).astype(np.float32)

def cameras():
    poses =[]
    for i in range(12):
        a=2*np.pi*i/12
        poses.append(look_at((0.9*np.cos(a),0.9*np.sin(a),0.25),(0,0,0.2)))

    for i in range(12):
        a = 2*np.pi*(i+0.5)/12
        poses.append(look_at((0.6*np.cos(a),0.6*np.sin(a),0.9),(0,0,0.2)))

    return np.stack(poses)


def main()->None:
    poses = cameras()
    depths = np.stack([render_box(p) for p in poses])
    intrinsics = np.tile(K, (len(poses),1,1))
    print(f"true size of the box: {TRUE.tolist()} m, {len(poses)} cameras\n")
    for voxel, truncation in CONFIGS:
        settings = FusionSettings(voxel,truncation,3.0,0.0,
                                  volume_origin_m=(-0.3,-0.3,-0.05), volume_lenght_m=0.6)
        started = time.monotonic()
        try:
            mesh = fuuse_depth_maps(depths,intrinsics,poses,settings)
        except Exception as error:
            print(f"Voxel {voxel*1000:4.1f} mm  truncation {truncation*1000:4.1f} mm -> {type(error).__name__}: {error}")
            continue
        extent = np.array(mesh_summary(mesh)["extent_m"])
        print(f"Voxel {voxel*1000:4.1f} mm  truncation {truncation*1000:4.1f} mm "
              f"extent {extent.round(3).tolist()} error(cm) {(100 * (extent-TRUE)).round(2).tolist()} "
              f"{time.monotonic() - started:4.1f} s")

if __name__ == "__main__":
    main()