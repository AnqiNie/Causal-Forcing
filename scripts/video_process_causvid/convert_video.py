# the following code is taken from FastVideo https://github.com/hao-ai-lab/FastVideo/tree/main
# Apache-2.0 License
import os
import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from moviepy import VideoFileClip
from skimage.transform import resize
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor


def is_16_9_ratio(width: int, height: int, tolerance: float = 0.1) -> bool:
    target_ratio = 16 / 9
    actual_ratio = width / height
    return abs(actual_ratio - target_ratio) <= (target_ratio * tolerance)


def resize_video(args_tuple):
    """
    Resize a single video file.
    args_tuple: (input_file, output_dir, width, height, fps, nframe)
    """
    input_file, output_file, width, height, fps, nframe = args_tuple
    output_file.unlink(missing_ok=True)

    # Load
    video = VideoFileClip(str(input_file))

    # Resize
    if not is_16_9_ratio(video.w, video.h):
        video.close()
        return (input_file.name, "skipped", "Not 16:9")

    resized = video.resized(new_size=(width, height))

    # Duration check
    if nframe == -1 and fps == -1:
        resized.write_videofile(str(output_file),
                                codec='libx264',
                                audio_codec='aac',
                                temp_audiofile=f'temp-audio-{input_file.stem}.m4a',
                                remove_temp=True,
                                logger=None)
    else:
        start_time = 0
        end_time = (nframe / fps)
        if resized.duration < (end_time - start_time):
            logging.warning(f"{input_file.name}: Video too short after cropping, skipping.")
            return (input_file.name, "skipped", "Video too short after cropping")

        # Crop the clip temporally using subclip
        clipped = resized.subclipped(start_time, end_time)
        clipped.write_videofile(str(output_file),
                                codec='libx264',
                                audio_codec='aac',
                                temp_audiofile=f'temp-audio-{input_file.stem}.m4a',
                                remove_temp=True,
                                logger=None,
                                fps=fps)
        clipped.close()

    video.close()
    resized.close()
    return (input_file.name, "success", None)


def process_folder(args):
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
    video_files = []
    output_paths = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if f.lower().endswith(video_extensions):
                video_files.append(Path(os.path.join(root, f)))
                relative_path = os.path.relpath(os.path.join(root, f), input_dir)
                output_paths.append(Path(os.path.join(output_dir, relative_path)))
    
    if not video_files:
        print(f"No video files found in {args.input_dir}")
        return

    print(f"Found {len(video_files)} videos")
    print(f"Target: {args.width}x{args.height} at {args.fps} fps and {args.nframe} frames")

    # Create output directories
    for folder in set(p.parent for p in output_paths):
        folder.mkdir(parents=True, exist_ok=True)

    # Prepare arguments for parallel processing
    process_args = [(video_file, output_path, args.width, args.height, args.fps, args.nframe) for video_file, output_path in zip(video_files, output_paths)]

    successful = 0
    skipped = 0
    failed = []

    resize_video(process_args[0])

    with tqdm(total=len(video_files), desc="Converting videos", dynamic_ncols=True) as pbar:
        with ThreadPoolExecutor(max_workers=args.nworker) as executor:
            # Submit all tasks
            future_to_file = {executor.submit(resize_video, arg): arg[0] for arg in process_args}

            # Process completed tasks
            for future in as_completed(future_to_file):
                filename, status, message = future.result()
                if status == "success":
                    successful += 1
                elif status == "skipped":
                    skipped += 1
                else:
                    failed.append((filename, message))
                pbar.update(1)

    # Print final summary
    print(f"\nDone! Processed: {successful}, Skipped: {skipped}, Failed: {len(failed)}")
    if failed:
        print("Failed files:")
        for fname, error in failed:
            print(f"- {fname}: {error}")


def parse_args():
    parser = argparse.ArgumentParser(
        description='Batch resize videos to specified resolution and FPS (16:9 only)')
    parser.add_argument('--input_dir', required=True,
                        help='Input directory containing video files')
    parser.add_argument('--output_dir', required=True,
                        help='Output directory for processed videos')
    parser.add_argument('--width', type=int, default=1280,
                        help='Target width in pixels (default: 848)')
    parser.add_argument('--height', type=int, default=720,
                        help='Target height in pixels (default: 480)')
    parser.add_argument('--fps', type=int, default=-1,
                        help='Target frames per second (default: -1)')
    parser.add_argument('--nframe', type=int, default=-1,
                        help='Target number of frames (default: -1)')
    parser.add_argument('--nworker', type=int, default=16,
                        help='Number of parallel workers (default: 16)')
    parser.add_argument('--log-file', default='convert_video.log',
                        help='Path to the log file (default: convert_video.log)')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        default='INFO',
                        help='Set the logging level (default: INFO)')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Configure logging
    logging.basicConfig(level=logging.DEBUG,
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(args.log_file)])
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    if not Path(args.input_dir).exists():
        logging.error(f"Input directory not found: {args.input_dir}")
        return

    start_time = time.time()
    process_folder(args)
    duration = time.time() - start_time
    logging.info(f"Batch processing completed in {duration:.2f} seconds")


if __name__ == "__main__":
    main()
