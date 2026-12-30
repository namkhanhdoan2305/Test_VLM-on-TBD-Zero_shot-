import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


def _default_downloader(
    repo_id: str,
    filename: str,
    local_dir: Path,
    token: str | None = None,
) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(local_dir),
        token=token,
    )


def _default_lister(repo_id: str, token: str | None = None) -> list[str]:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    return api.list_repo_files(repo_id=repo_id, repo_type="dataset")


def _ensure_in_dir(downloaded: Path, target_dir: Path, filename: str) -> Path:
    resolved_dir = target_dir.resolve()
    if downloaded.parent.resolve().is_relative_to(resolved_dir):
        return downloaded
    if downloaded.resolve().is_relative_to(resolved_dir):
        return downloaded
    dest = target_dir / Path(filename).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(downloaded, dest)
    return dest


class VideoLease:
    def __init__(
        self,
        video_id: str,
        repo_video: str,
        video_path_template: str,
        tmp_dir: str | Path,
        token: str | None = None,
        local_video_dir: str | Path | None = None,
        downloader: Callable[..., str | Path] | None = None,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> None:
        self.video_id = video_id
        self.repo_video = repo_video
        self.video_path_template = video_path_template
        self.tmp_dir = Path(tmp_dir)
        self.token = token
        self.local_video_dir = Path(local_video_dir) if local_video_dir is not None else None
        self.downloader = downloader
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._lease_dir: Path | None = None
        self._owns_temp_file = False

    def _find_local_video(self) -> Path | None:
        if self.local_video_dir is None:
            return None
        remote_rel = self.video_path_template.format(video_id=self.video_id)
        candidates = (
            self.local_video_dir / f"{self.video_id}_kinect.mp4",
            self.local_video_dir / f"{self.video_id}.mp4",
            self.local_video_dir / remote_rel,
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _cleanup_lease_dir(self) -> None:
        if self._owns_temp_file and self._lease_dir is not None:
            shutil.rmtree(self._lease_dir, ignore_errors=True)
            self._lease_dir = None
            self._owns_temp_file = False

    def __enter__(self) -> Path:
        local_path = self._find_local_video()
        if local_path is not None:
            self._owns_temp_file = False
            self._lease_dir = None
            return local_path

        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        lease_dir = Path(tempfile.mkdtemp(prefix=f"{self.video_id}_", dir=self.tmp_dir))
        self._lease_dir = lease_dir
        self._owns_temp_file = True

        remote_path = self.video_path_template.format(video_id=self.video_id)
        download_fn = self.downloader or _default_downloader

        last_exc: Exception | None = None
        attempts = max(1, self.max_retries)
        try:
            for attempt in range(attempts):
                try:
                    raw_path = Path(
                        download_fn(
                            repo_id=self.repo_video,
                            filename=remote_path,
                            local_dir=lease_dir,
                            token=self.token,
                        )
                    )
                    return _ensure_in_dir(raw_path, lease_dir, remote_path)
                except Exception as exc:
                    last_exc = exc
                    if attempt + 1 < attempts and self.retry_delay > 0:
                        time.sleep(self.retry_delay * (2**attempt))

            assert last_exc is not None
            raise last_exc
        except BaseException:
            self._cleanup_lease_dir()
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self._cleanup_lease_dir()
        return False


def download_meta_files(
    repo_meta: str,
    filenames: list[str],
    dest_dir: str | Path,
    token: str | None = None,
    downloader: Callable[..., str | Path] | None = None,
) -> dict[str, Path]:
    dest_path = Path(dest_dir)
    dest_path.mkdir(parents=True, exist_ok=True)
    download_fn = downloader or _default_downloader
    downloaded_files: dict[str, Path] = {}
    for filename in filenames:
        raw_path = Path(
            download_fn(
                repo_id=repo_meta,
                filename=filename,
                local_dir=dest_path,
                token=token,
            )
        )
        downloaded_files[filename] = _ensure_in_dir(raw_path, dest_path, filename)
    return downloaded_files


def list_video_ids(
    repo_video: str,
    token: str | None = None,
    lister: Callable[..., list[str]] | None = None,
) -> set[str]:
    list_fn = lister or _default_lister
    repo_files = list_fn(repo_id=repo_video, token=token)
    video_ids: set[str] = set()
    for file_path in repo_files:
        if not file_path.endswith(".mp4"):
            continue
        stem = Path(file_path).stem
        if stem.endswith("_battery") or stem.endswith("_tracker"):
            continue
        video_ids.add(stem.removesuffix("_kinect"))
    return video_ids
