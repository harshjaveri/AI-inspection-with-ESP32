from pathlib import Path
import cv2


def extract_frames(video_path: str, output_dir: str, every_n_frames: int = 1, image_ext: str = "jpg") -> int:
    """Extract frames from a video and save them into a folder."""
    if every_n_frames < 1:
        raise ValueError("every_n_frames must be at least 1")

    video_file = Path(video_path)
    if not video_file.is_file():
        raise FileNotFoundError(f"Video not found: {video_file}")

    out_folder = Path(output_dir)
    out_folder.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_file}")

    frame_index = 0
    saved_count = 0
    ext = image_ext.lstrip(".").lower()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % every_n_frames == 0:
                filename = out_folder / f"frame_{frame_index:06d}.{ext}"
                if not cv2.imwrite(str(filename), frame):
                    raise IOError(f"Failed to write frame to {filename}")
                saved_count += 1

            frame_index += 1
    finally:
        cap.release()

    return saved_count


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract frames from an inspection video.")
    parser.add_argument("--video", required=True, help="Path to source video file")
    parser.add_argument("--out", required=True, help="Destination directory for extracted frames")
    parser.add_argument("--every", type=int, default=1, help="Extract every N-th frame")
    parser.add_argument("--ext", default="jpg", help="Image extension (jpg/png)")
    args = parser.parse_args()

    count = extract_frames(
        video_path=args.video,
        output_dir=args.out,
        every_n_frames=args.every,
        image_ext=args.ext,
    )
    print(f"Saved {count} frames.")