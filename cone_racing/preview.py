"""Preview circuit geometry offline, or spawn the CARLA scene and save images."""
from pathlib import Path
import json
import queue
import csv
from cone_racing.cli import parser, config, effective_config
from cone_racing.settings import project_path
from cone_racing.tracks.map_catalog import create_track


def plot_track(output, settings=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from cone_racing.settings import load_config
    settings=settings or load_config()
    track=create_track(settings['map'],settings['track'])
    c=track.config
    samples_s=np.linspace(0,c.length,3001)
    xy, yaw = track.pose(samples_s)
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.set_facecolor('#e9e9e9')
    ax.scatter(track.cones[:, 0], track.cones[:, 1], c='#ef7800', marker='^', s=12, label='Traffic cones')
    ax.plot(xy[:, 0], xy[:, 1], '--', color='#555555', linewidth=0.8, label='Centerline (evaluation only)')
    start,heading=track.pose(0)
    normal=np.array([-np.sin(heading),np.cos(heading)])
    finish=np.vstack((start-c.width/2*normal,start+c.width/2*normal))
    ax.plot(finish[:,0],finish[:,1],color='black',linewidth=2,label='Start / finish')
    for s in np.linspace(0,c.length,7,endpoint=False):
        point,angle=track.pose(s)
        ax.arrow(point[0],point[1],2*np.cos(angle),2*np.sin(angle),head_width=1.1,color='#286090',length_includes_head=True)
    ax.set(xlim=(-90, 90), ylim=(-55, 55), xlabel='CARLA x [m]', ylabel='CARLA y [m]',
           title='%s | length %g m | width %g m | %d cones' % (track.map_id,c.length,c.width,len(track.cones)))
    ax.set_aspect('equal')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(str(output/'layout.png'), dpi=150)
    plt.close(fig)
    (output/'training_pad.xodr').write_text(track.opendrive_text, encoding='utf-8')
    data=dict(map_id=track.map_id,map_name=track.map_name,kind=track.map_kind,
              source_map=track.source_map,length_m=c.length,width_m=c.width,
              radius_m=c.radius if track.map_kind=='stadium' else None,
              straight_m=track.straight,cones=track.cones.tolist())
    if hasattr(track,'curvature'):
        curvature=track.curvature(samples_s)
        data.update(min_radius_m=float(1/np.max(np.abs(curvature))),
                    curvature_sign_changes=int(np.count_nonzero(np.diff(np.sign(curvature)))))
    (output/'track.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    with (output/'centerline.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow(['s_m','x_m','y_m','yaw_rad'])
        writer.writerows(np.column_stack((samples_s,xy,yaw)))
    with (output/'cones.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow(['x_m','y_m'])
        writer.writerows(track.cones)


def main():
    p = parser(__doc__)
    p.add_argument('--offline', action='store_true')
    p.add_argument('--output', default=p.settings['preview']['output'])
    p.add_argument('--steps', type=int, default=p.settings['preview']['steps'])
    args = p.parse_args()
    output = project_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    plot_track(output,effective_config(args))
    if args.offline:
        print('Saved geometry:', output.resolve(), flush=True)
        return
    import carla
    import cv2
    from cone_racing.envs.cone_track_env import ConeTrackEnv
    env, overhead = None, None
    try:
        env = ConeTrackEnv(config(args))
        obs, info = env.reset(seed=args.seed, options={'start_s': 0, 'lateral': 0})
        bp = env.world.get_blueprint_library().find('sensor.camera.rgb')
        for key, value in {'image_size_x': '1280', 'image_size_y': '800', 'fov': '110'}.items():
            bp.set_attribute(key, value)
        overhead = env.world.spawn_actor(bp, carla.Transform(carla.Location(z=60), carla.Rotation(pitch=-90, yaw=90)))
        q = queue.Queue(16)
        overhead.listen(lambda image: env._enqueue(q, image))
        for _ in range(max(args.steps, 3)):
            env._capture()
        env._frame(q, env.snapshot.frame).save_to_disk(str(output/'overhead.png'))
        cv2.imwrite(str(output/'detections.png'), cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR))
        info = env._info('preview', 'not_run')
        (output/'preview.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
        print(json.dumps(info), flush=True)
        print('Saved preview:', output.resolve(), flush=True)
    finally:
        if overhead is not None:
            overhead.stop()
            overhead.destroy()
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
