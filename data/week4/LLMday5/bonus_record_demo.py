import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record a short screen demo video and write a cue-sheet manifest."
    )
    parser.add_argument("--duration", type=int, default=90, help="Recording length in seconds")
    parser.add_argument("--fps", type=int, default=15, help="Frames per second")
    parser.add_argument("--output-dir", default=".", help="Directory for output files")
    parser.add_argument(
        "--script-only",
        action="store_true",
        help="Write the manifest/cue sheet without attempting screen capture",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = out_dir / f"week4_day5_bonus_demo_{timestamp}.mp4"
    manifest_path = out_dir / "bonus_demo_recording_manifest.json"

    cue_sheet = [
        {"t_sec": 0, "action": "Walk through README.md architecture, setup, and .env.example"},
        {"t_sec": 20, "action": "Show task2_demo_output.json success score, skills, and reasoning"},
        {"t_sec": 45, "action": "Show step_2_failure_case_wrong_type (415 Unsupported file type)"},
        {"t_sec": 65, "action": "Show pytest + coverage results in terminal"},
        {"t_sec": 80, "action": "Answer 'Can it be wrong?' and 'How do you stop bias?'"},
    ]

    recorded = False
    method = "none"
    error_note = ""

    if not args.script_only:
        locator = ["where", "ffmpeg"] if sys.platform == "win32" else ["which", "ffmpeg"]
        ffmpeg_check = run_cmd(locator, check=False)
        if ffmpeg_check.returncode == 0:
            if sys.platform == "win32":
                method = "ffmpeg_gdigrab"
                cmd = [
                    "ffmpeg", "-y", "-f", "gdigrab",
                    "-framerate", str(args.fps), "-t", str(args.duration),
                    "-i", "desktop", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(video_path),
                ]
            else:
                method = "ffmpeg_x11grab"
                cmd = [
                    "ffmpeg", "-y", "-f", "x11grab",
                    "-framerate", str(args.fps), "-t", str(args.duration),
                    "-i", ":0.0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(video_path),
                ]
            proc = subprocess.run(cmd, text=True, capture_output=True)
            if proc.returncode == 0 and video_path.exists():
                recorded = True
            else:
                error_note = proc.stderr.strip()[-400:]
        else:
            error_note = "ffmpeg not found in PATH; use Xbox Game Bar (Win+Alt+R) or OBS."

    manifest = {
        "challenge": "Week 4 Day 5 - Bonus Challenge: Short Screen Demo Video",
        "recorded_at": datetime.now().isoformat(),
        "duration_seconds": args.duration,
        "fps": args.fps,
        "recorded": recorded,
        "method": method,
        "video_file": str(video_path) if recorded else None,
        "fallback_recorders": ["Win + Alt + R (Xbox Game Bar)", "OBS Studio", "Loom"],
        "cue_sheet": cue_sheet,
        "notes": error_note or "Ready for submission.",
    }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()