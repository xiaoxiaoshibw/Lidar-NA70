"""ROS2 Humble wrapper package for the unified NA70 causal thin-wire tracker."""
from pathlib import Path
import sys


def ensure_na70_core_on_path() -> Path | None:
    """Add repository ``packages/na70_core`` to ``sys.path`` if not installed in site-packages."""
    try:
        import na70_core  # noqa: F401
        return Path(na70_core.__file__).resolve().parents[1]
    except ImportError:
        pass
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "packages" / "na70_core"
        if (candidate / "na70_core" / "__init__.py").is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return candidate
    return None
