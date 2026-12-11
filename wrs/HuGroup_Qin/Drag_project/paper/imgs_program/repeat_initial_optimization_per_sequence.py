"""Give each of the first three saved motions its own initial/optimization intro.

Reuses the existing frame-accurate recordings. Each saved mode sequence follows
the same optimized object trajectory, so its initial and optimization history
is shared and repeated before that motion. No optimization is rerun.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compose(row, source, output):
    name = row['preset']
    video = source / f'{name}.mp4'
    source_meta = source / f'{name}.json'
    m = json.loads(source_meta.read_text())
    assert m['sequence_count'] == 3 and sha(video) == m['video_sha256']
    motions = [c for c in m['chapters'] if 'sequence_index' in c]
    assert [c['sequence_index'] for c in motions] == [0, 1, 2]
    prefix_end = motions[0]['start_frame']
    original_intro = [c for c in m['chapters'] if 'sequence_index' not in c]
    assert [c['name'] for c in original_intro] == [
        'Start and goal', 'Initial trajectory', 'Trajectory optimization',
    ]
    assert all(c['start_frame'] < prefix_end for c in original_intro)
    segments = []
    chapters = []
    blocks = []
    count = 0
    for i, motion in enumerate(motions):
        start = motion['start_frame']
        end = motions[i+1]['start_frame'] if i < 2 else m['frames']
        block_start = count
        for chapter in original_intro:
            chapters.append(dict(
                name=chapter['name'], sequence_index=i,
                start_frame=count+chapter['start_frame'],
                start_s=(count+chapter['start_frame']) / m['fps'],
            ))
        segments.append(dict(start=0, end=prefix_end, sequence=i, intro=True))
        count += prefix_end
        chapters.append(dict(name='Optimized motion', sequence_index=i,
                             start_frame=count, start_s=count/m['fps']))
        segments.append(dict(start=start, end=end, sequence=i, intro=False))
        count += end-start
        blocks.append(dict(sequence_index=i, start_frame=block_start,
                           start_s=block_start/m['fps'], end_frame=count,
                           source_motion_start_frame=start, source_motion_end_frame=end))
    target = output / f'{name}.mp4'
    partial = output / f'{name}.partial.mp4'
    if target.exists() or partial.exists():
        raise FileExistsError(target)
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'warning', '-n',
               '-filter_complex_threads', '2']
    # Separate demuxers let concat read each range without buffering a whole
    # decoded movie in split branches. Frame-based trims avoid keyframe cuts.
    for segment in segments:
        command += ['-threads', '1', '-i', str(video)]
    filters = []
    for i, s in enumerate(segments):
        f = f"[{i}:v]trim=start_frame={s['start']}:end_frame={s['end']},setpts=PTS-STARTPTS"
        if s['intro']:
            f += (",drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:"
                  f"text='Sequence {s['sequence']+1}/3':fontsize=28:fontcolor=0x333333:"
                  "x=w-tw-50:y=35:box=1:boxcolor=white@0.85:boxborderw=8")
        filters.append(f + f'[part{i}]')
    filters.append(''.join(f'[part{i}]' for i in range(6)) + 'concat=n=6:v=1:a=0[video]')
    command += ['-filter_complex', ';'.join(filters), '-map', '[video]', '-an',
                '-c:v', 'libx264', '-preset', 'fast', '-crf', '16', '-threads', '4',
                '-pix_fmt', 'yuv420p', '-r', str(m['fps']), '-movflags', '+faststart', str(partial)]
    print('START', name, 'expected frames', count, flush=True)
    with (output / 'logs' / f'{name}.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration',
        '-of', 'json', str(partial),
    ]))
    stream = probe['streams'][0]
    assert int(stream['nb_frames']) == count, (name, probe, count)
    assert stream['width'] == m['width'] == 1920
    assert stream['height'] == m['height'] == 1080
    assert stream['avg_frame_rate'] == '30/1'
    assert abs(float(probe['format']['duration']) - count/m['fps']) < .04
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-threads', '2',
                    '-i', str(partial), '-f', 'null', '-'], check=True)
    partial.rename(target)
    metadata = dict(m)
    metadata.update(
        frames=count, duration_s=count/m['fps'], chapters=chapters, sequence_blocks=blocks,
        video=str(target), video_sha256=sha(target),
        layout='initial_and_optimization_before_each_saved_motion',
        shared_intro_policy='repeat_the_recorded_fixed_trajectory_history_for_each_mode_sequence',
        composition_sources={str(video):sha(video), str(source_meta):sha(source_meta),
                             str(Path(__file__).resolve()):sha(__file__)},
        source_segments=segments,
    )
    (output / f'{name}.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print('DONE', name, f"{count/m['fps']:.2f}s", flush=True)
    return dict(preset=name, path=str(target), duration_s=count/m['fps'],
                frames=count, sequences=3, complete_blocks=3, sha256=metadata['video_sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output/'logs').mkdir(exist_ok=True)
    request = json.loads((source/'recording_request.json').read_text())
    request['layout'] = 'three_complete_initial_optimization_motion_blocks'
    (output/'recording_request.json').write_text(json.dumps(request,indent=2)+'\n')
    started = time.time()
    completed = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(compose, row, source, output) for row in request['presets']]
        for future in as_completed(futures):
            completed.append(future.result())
            (output/'batch_status.json').write_text(json.dumps(dict(completed=completed,total=9,
                         elapsed_s=time.time()-started),indent=2)+'\n')
    order = {r['preset']:i for i,r in enumerate(request['presets'])}
    completed.sort(key=lambda r:order[r['preset']])
    assert len(completed) == 9
    (output/'COMPLETE.json').write_text(json.dumps(dict(
        completed=completed, total=9, sequences_recorded=27, complete_blocks=27,
        checks='each of 27 motions has its own complete initial and optimization intro; exact frame counts and full decode passed',
        elapsed_s=time.time()-started),indent=2)+'\n')
    print('ALL_COMPLETE 9 videos / 27 complete blocks',flush=True)


if __name__ == '__main__':
    main()
