import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Optional

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

app = FastAPI(
    title="Lula AI Video Renderer API",
    version="1.0.0",
    description="Prototype API: project ZIP to MP4 using FFmpeg."
)

MAX_UPLOAD_BYTES = 40 * 1024 * 1024
MAX_UNPACKED_BYTES = 120 * 1024 * 1024
MAX_SCENES = 12
MAX_TOTAL_DURATION = 90
MAX_SCENE_DURATION = 20
DEFAULT_WIDTH = 854
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 24

def authorize(authorization: Optional[str]):
    expected = os.getenv("LULA_API_TOKEN", "").strip()
    if not expected:
        return
    if authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized")

def safe_member_path(base: Path, member: str) -> Path:
    # Reject absolute paths, traversal, and Windows-style path tricks.
    normalized = member.replace("\\", "/")
    p = PurePosixPath(normalized)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise HTTPException(status_code=400, detail=f"Unsafe project path: {member}")
    target = (base / Path(*p.parts)).resolve()
    if base.resolve() not in target.parents and target != base.resolve():
        raise HTTPException(status_code=400, detail="Project path escapes workspace")
    return target

def extract_project(zip_path: Path, workdir: Path) -> Path:
    project_dir = workdir / "project"
    project_dir.mkdir()
    total = 0
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                target = safe_member_path(project_dir, info.filename)
                total += info.file_size
                if total > MAX_UNPACKED_BYTES:
                    raise HTTPException(status_code=413, detail="Unpacked project exceeds 120 MB")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Invalid ZIP file")
    if not (project_dir / "project.json").is_file():
        raise HTTPException(status_code=400, detail="project.json is missing")
    return project_dir

def run_ffmpeg(args, timeout=240):
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=408, detail="Render timed out")
    if proc.returncode != 0:
        # Keep client response concise; full diagnostic goes to server logs.
        print("FFmpeg error:", proc.stderr[-5000:])
        raise HTTPException(status_code=500, detail="FFmpeg failed; inspect server logs")
    return proc

@app.get("/health")
def health():
    return {"status": "ok", "service": "lula-renderer", "version": "1.0.0"}

@app.get("/v1/limits")
def limits(authorization: Optional[str] = Header(default=None)):
    authorize(authorization)
    return {
        "profile": "prototype",
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "max_unpacked_mb": MAX_UNPACKED_BYTES // (1024 * 1024),
        "max_scenes": MAX_SCENES,
        "max_total_duration_seconds": MAX_TOTAL_DURATION,
        "max_scene_duration_seconds": MAX_SCENE_DURATION,
        "default_resolution": f"{DEFAULT_WIDTH}x{DEFAULT_HEIGHT}",
        "fps": DEFAULT_FPS,
        "note": "Limits are conservative for free-tier testing."
    }

@app.post("/v1/render")
async def render(
    project_zip: UploadFile = File(...),
    authorization: Optional[str] = Header(default=None)
):
    authorize(authorization)

    if not project_zip.filename or not project_zip.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Upload a .zip project package")

    tmp = tempfile.mkdtemp(prefix="lula_")
    workdir = Path(tmp)
    try:
        zip_path = workdir / "input.zip"
        size = 0
        with zip_path.open("wb") as out:
            while True:
                chunk = await project_zip.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="ZIP exceeds 40 MB")
                out.write(chunk)

        project_dir = extract_project(zip_path, workdir)
        try:
            manifest = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
        except Exception:
            raise HTTPException(status_code=400, detail="project.json is not valid JSON")

        scenes = manifest.get("scenes")
        if not isinstance(scenes, list) or not scenes:
            raise HTTPException(status_code=400, detail="project.json needs a non-empty scenes array")
        if len(scenes) > MAX_SCENES:
            raise HTTPException(status_code=400, detail=f"Maximum {MAX_SCENES} scenes for prototype")

        width = int(manifest.get("width", DEFAULT_WIDTH))
        height = int(manifest.get("height", DEFAULT_HEIGHT))
        fps = int(manifest.get("fps", DEFAULT_FPS))
        if width < 160 or height < 160 or width > 1280 or height > 720:
            raise HTTPException(status_code=400, detail="Prototype resolution must be between 160x160 and 1280x720")
        if fps not in (24, 25, 30):
            raise HTTPException(status_code=400, detail="FPS must be 24, 25, or 30")

        durations = [float(scene.get("duration", 0)) for scene in scenes]
        if any(d <= 0 or d > MAX_SCENE_DURATION for d in durations):
            raise HTTPException(status_code=400, detail="Each scene duration must be between 0 and 20 seconds")
        total_duration = sum(durations)
        if total_duration > MAX_TOTAL_DURATION:
            raise HTTPException(status_code=400, detail=f"Total duration exceeds {MAX_TOTAL_DURATION} seconds")

        segment_files = []
        for idx, (scene, duration) in enumerate(zip(scenes, durations), start=1):
            image_rel = scene.get("image")
            if not image_rel:
                raise HTTPException(status_code=400, detail=f"Missing image path in scene {idx}")
            image_path = safe_member_path(project_dir, image_rel)
            if not image_path.is_file():
                raise HTTPException(status_code=400, detail=f"Missing scene image: {image_rel}")

            segment = workdir / f"scene_{idx:02d}.mp4"
            vf = (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
                f"setsar=1,fps={fps},format=yuv420p"
            )
            args = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-loop", "1", "-i", str(image_path), "-t", str(duration),
                "-vf", vf, "-an",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30",
                "-movflags", "+faststart", str(segment)
            ]
            run_ffmpeg(args)
            segment_files.append(segment)

        concat_path = workdir / "concat_list.txt"
        with concat_path.open("w", encoding="utf-8") as f:
            for segment in segment_files:
                escaped = str(segment).replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        silent_video = workdir / "silent.mp4"
        run_ffmpeg([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_path),
            "-c", "copy", "-movflags", "+faststart", str(silent_video)
        ])

        output = workdir / "lula_final.mp4"
        audio_rel = manifest.get("audio")
        if audio_rel:
            audio_path = safe_member_path(project_dir, audio_rel)
            if not audio_path.is_file():
                raise HTTPException(status_code=400, detail=f"Missing audio file: {audio_rel}")
            run_ffmpeg([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(silent_video), "-i", str(audio_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                "-shortest", "-movflags", "+faststart", str(output)
            ])
        else:
            shutil.copyfile(silent_video, output)

        return FileResponse(
            path=output,
            media_type="video/mp4",
            filename="lula_final.mp4",
            background=BackgroundTask(shutil.rmtree, tmp, ignore_errors=True)
        )
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
