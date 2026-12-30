from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Role = Literal["planner", "executor", "executor_retry", "verifier"]


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _parse_csv(name: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    # Paths
    base_dir: Path
    prompts_dir: Path
    verify_script_path: Path
    repo_path: Path
    base_branch: str
    worktree_root: Path
    worktree_copy_files: tuple[str, ...]
    worktree_symlink_files: tuple[str, ...]
    worktree_install_cmd: str

    # Core infra & observability
    db_uri: str = field(repr=False)
    langfuse_base_url: str
    langfuse_public_key: str
    langfuse_secret_key: str = field(repr=False)
    require_langfuse: bool

    # Models & auth
    openai_api_key: str = field(repr=False)
    openai_base_url: str | None
    models: dict[Role, str]

    # Guardrails
    verify_test_cmd: str
    require_security_scans: bool
    semgrep_config: str
    max_retries: int
    command_timeout_seconds: int

    # Step caps
    max_tool_steps_planner: int
    max_tool_steps_executor: int
    max_tool_steps_verifier: int

    @classmethod
    def from_env(cls, validate_repo: bool = True) -> Settings:
        base_dir = Path(__file__).resolve().parent

        repo_raw = os.getenv("REPO_PATH", "").strip()
        repo_path = Path(repo_raw).expanduser().resolve() if repo_raw else Path()
        if validate_repo:
            if not repo_raw or not repo_path.is_dir():
                raise ValueError(f"REPO_PATH does not exist or is not a directory: {repo_raw!r}")
            # .git is a directory in normal clones and a file in git worktrees
            if not (repo_path / ".git").exists():
                raise ValueError(f"REPO_PATH is not a git repository: {repo_path}")

        wt_raw = os.getenv("WORKTREE_ROOT", "./worktrees").strip() or "./worktrees"
        wt_path = Path(wt_raw).expanduser()
        worktree_root = wt_path.resolve() if wt_path.is_absolute() else (base_dir / wt_path).resolve()

        return cls(
            base_dir=base_dir,
            prompts_dir=base_dir / "prompts",
            verify_script_path=base_dir / "scripts" / "verify.sh",
            repo_path=repo_path,
            base_branch=os.getenv("BASE_BRANCH", "").strip(),
            worktree_root=worktree_root,
            worktree_copy_files=_parse_csv("WORKTREE_COPY_FILES", (".env",)),
            worktree_symlink_files=_parse_csv("WORKTREE_SYMLINK_FILES"),
            worktree_install_cmd=os.getenv("WORKTREE_INSTALL_CMD", "").strip(),
            db_uri=os.getenv("DB_URI", "").strip(),
            langfuse_base_url=os.getenv("LANGFUSE_BASE_URL", "").strip(),
            langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY", "").strip(),
            langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY", "").strip(),
            require_langfuse=_parse_bool("REQUIRE_LANGFUSE", False),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
            models={
                "planner": os.getenv("PLANNER_MODEL", "").strip(),
                "executor": os.getenv("EXECUTOR_MODEL", "").strip(),
                "executor_retry": os.getenv("EXECUTOR_RETRY_MODEL", "").strip(),
                "verifier": os.getenv("VERIFIER_MODEL", "").strip(),
            },
            verify_test_cmd=os.getenv("VERIFY_TEST_CMD", "").strip(),
            require_security_scans=_parse_bool("REQUIRE_SECURITY_SCANS", True),
            semgrep_config=os.getenv("SEMGREP_CONFIG", "auto").strip() or "auto",
            max_retries=_parse_int("MAX_RETRIES", 2),
            command_timeout_seconds=_parse_int("COMMAND_TIMEOUT_SECONDS", 120),
            max_tool_steps_planner=_parse_int("MAX_TOOL_STEPS_PLANNER", 25),
            max_tool_steps_executor=_parse_int("MAX_TOOL_STEPS_EXECUTOR", 40),
            max_tool_steps_verifier=_parse_int("MAX_TOOL_STEPS_VERIFIER", 15),
        )


def build_llm(role: Role, settings: Settings):
    from langchain_openai import ChatOpenAI  # lazy import keeps config.py fast & light

    prefix = role.upper()
    model = settings.models[role]
    if not model:
        raise ValueError(f"Missing model configuration: set {prefix}_MODEL in .env")

    api_key = os.getenv(f"{prefix}_API_KEY", "").strip() or settings.openai_api_key
    base_url = os.getenv(f"{prefix}_BASE_URL", "").strip() or settings.openai_base_url
    if not api_key:
        raise ValueError(f"Missing API key: set {prefix}_API_KEY or OPENAI_API_KEY in .env")

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
    )