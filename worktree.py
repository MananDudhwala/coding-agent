from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

_TICKET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_MAX_UNTRACKED_FILE_CHARS = 6000


def validate_ticket_id(ticket_id: str) -> str:
    """Validate ticket ID so it is safe in both filesystem paths and git branch names."""
    if (
        not _TICKET_ID_RE.match(ticket_id)
        or ".." in ticket_id
        or ticket_id.endswith(".")
        or ticket_id.endswith(".lock")
    ):
        raise ValueError(
            f"Invalid ticket_id {ticket_id!r}. "
            "Use 1-64 chars of [A-Za-z0-9._-], starting with alphanumeric, without '..' or trailing '.' / '.lock'."
        )
    return ticket_id


def _run_git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"git {' '.join(args)} failed (exit {proc.returncode}): {detail}")
    return proc.stdout.strip()


def _branch_exists(repo_path: Path, branch_name: str) -> bool:
    proc = subprocess.run(
        ["git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}"],
        cwd=repo_path,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def _resolve_base_branch(repo_path: Path, base_branch: str) -> str:
    if base_branch.strip():
        return base_branch.strip()
    current = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_path)
    # If repo_path is in detached HEAD state, branch off the current commit
    return "HEAD" if current == "HEAD" else current


def _sync_ignored_files(
    repo_root: Path,
    wt_root: Path,
    files: tuple[str, ...],
    *,
    symlink: bool,
) -> None:
    for raw_rel in files:
        rel = raw_rel.strip()
        if not rel:
            continue
        rel_path = Path(rel)
        if rel_path.is_absolute():
            raise ValueError(f"Worktree file entry must be relative, got: {rel!r}")

        src = (repo_root / rel_path).resolve()
        if not src.is_relative_to(repo_root):
            raise ValueError(f"Source file escapes REPO_PATH: {rel!r}")
        if not src.exists():
            continue

        # Check parent inside wt_root (for symlinks, final dst.resolve() points to repo_root by design)
        dst_parent = (wt_root / rel_path.parent).resolve()
        if not dst_parent.is_relative_to(wt_root):
            raise ValueError(f"Destination path escapes worktree: {rel!r}")
        dst = dst_parent / rel_path.name

        if dst.exists() or dst.is_symlink():
            continue

        dst_parent.mkdir(parents=True, exist_ok=True)
        if symlink:
            dst.symlink_to(src)
        else:
            if not (wt_root / rel_path).resolve().is_relative_to(wt_root):
                raise ValueError(f"Copy destination escapes worktree: {rel!r}")
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)


def prepare_worktree(
    repo_path: Path,
    worktree_root: Path,
    ticket_id: str,
    base_branch: str = "",
    copy_files: tuple[str, ...] = (".env",),
    symlink_files: tuple[str, ...] = (),
    install_cmd: str = "",
    command_timeout_seconds: int = 120,
) -> tuple[Path, str, str]:
    """Create or idempotently reuse an isolated git worktree for a ticket.

    Returns (worktree_path, branch_name, resolved_base_branch).
    """
    validate_ticket_id(ticket_id)

    repo_root = repo_path.resolve()
    wt_root = worktree_root.resolve()
    worktree_path = (wt_root / ticket_id).resolve()
    if not worktree_path.is_relative_to(wt_root):
        raise ValueError(f"Worktree path escapes WORKTREE_ROOT: {worktree_path}")

    branch_name = f"agent/{ticket_id}"
    resolved_base = _resolve_base_branch(repo_root, base_branch)

    # Idempotent reuse on retry / replan: keep existing edits intact
    if worktree_path.exists():
        if not (worktree_path / ".git").exists():
            raise RuntimeError(
                f"Path exists but is not a git worktree: {worktree_path}"
            )
        current_branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=worktree_path)
        if current_branch != branch_name:
            raise RuntimeError(
                f"Existing worktree {worktree_path} is on branch {current_branch!r}, "
                f"expected {branch_name!r}."
            )
        return worktree_path, branch_name, resolved_base

    wt_root.mkdir(parents=True, exist_ok=True)
    if _branch_exists(repo_root, branch_name):
        _run_git(["worktree", "add", str(worktree_path), branch_name], cwd=repo_root)
    else:
        _run_git(
            ["worktree", "add", "-b", branch_name, str(worktree_path), resolved_base],
            cwd=repo_root,
        )

    _sync_ignored_files(repo_root, worktree_path, copy_files, symlink=False)
    _sync_ignored_files(repo_root, worktree_path, symlink_files, symlink=True)

    if install_cmd.strip():
        try:
            proc = subprocess.run(
                install_cmd.strip(),
                cwd=worktree_path,
                shell=True,
                capture_output=True,
                text=True,
                timeout=command_timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"WORKTREE_INSTALL_CMD timed out after {command_timeout_seconds}s: {install_cmd!r}"
            ) from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-2000:]
            raise RuntimeError(
                f"WORKTREE_INSTALL_CMD failed (exit {proc.returncode}): {detail}"
            )

    return worktree_path, branch_name, resolved_base


def _preview_untracked_file(path: Path, max_chars: int = _MAX_UNTRACKED_FILE_CHARS) -> str:
    try:
        head = path.read_bytes()[:4096]
    except OSError as exc:
        return f"<unreadable: {exc}>"
    if b"\x00" in head:
        return "<binary file omitted>"

    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"<unreadable: {exc}>"

    if len(content) > max_chars:
        return content[:max_chars] + f"\n... [truncated, {len(content) - max_chars} more chars]"
    return content


def get_worktree_diff(worktree_path: Path, max_chars: int = 40000) -> str:
    """Return status, diff stat, tracked diff, and previews of untracked files."""
    wt_root = worktree_path.resolve()
    status = _run_git(["status", "--short"], cwd=wt_root)
    diff_stat = _run_git(["diff", "--stat"], cwd=wt_root)
    tracked_diff = _run_git(["diff"], cwd=wt_root)
    untracked_raw = _run_git(["ls-files", "--others", "--exclude-standard"], cwd=wt_root)
    untracked_files = [line.strip() for line in untracked_raw.splitlines() if line.strip()]

    sections = [
        "=== GIT STATUS ===",
        status or "(clean)",
        "",
        "=== GIT DIFF STAT ===",
        diff_stat or "(no tracked changes)",
        "",
        "=== TRACKED DIFF ===",
        tracked_diff or "(empty)",
    ]

    if untracked_files:
        sections.extend(["", "=== UNTRACKED FILES ==="])
        for rel in untracked_files:
            file_path = (wt_root / rel).resolve()
            if not file_path.is_relative_to(wt_root) or not file_path.is_file():
                continue
            sections.append(f"--- NEW FILE: {rel} ---")
            sections.append(_preview_untracked_file(file_path))

    combined = "\n".join(sections)
    if len(combined) > max_chars:
        return (
            combined[:max_chars]
            + f"\n\n... [diff truncated at {max_chars} chars, total {len(combined)} chars] ..."
        )
    return combined


def cleanup_hint(ticket_id: str, worktree_path: Path, repo_path: Path | None = None) -> str:
    """Return manual merge/cleanup commands (never auto-merged or auto-pushed)."""
    git_prefix = f'git -C "{repo_path}"' if repo_path else "git"
    return (
        f'{git_prefix} worktree remove "{worktree_path}"\n'
        f"{git_prefix} branch -d agent/{ticket_id}"
    )
