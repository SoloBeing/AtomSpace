import json
import math
from dataclasses import dataclass
from pathlib import Path

from ..config import ScenePaths
from ..ingest.route import Track

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class ScaleReference:
    """Two points in recon space and the real-world distance between them."""

    a: Vec3
    b: Vec3
    distance_m: float

    def factor(self) -> float:
        d = math.dist(self.a, self.b)
        if d <= 0 or self.distance_m <= 0:
            raise ValueError("Scale reference needs two distinct points and a positive distance.")
        return self.distance_m / d


def save_reference(ref: ScaleReference, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"a": list(ref.a), "b": list(ref.b), "distance_m": ref.distance_m}, indent=2))


def load_reference(path: Path) -> ScaleReference:
    d = json.loads(path.read_text())
    return ScaleReference(a=tuple(d["a"]), b=tuple(d["b"]), distance_m=d["distance_m"])


def metric_factor(paths: ScenePaths) -> tuple[float, str] | None:
    """Recon-to-meters factor and its source, or None if the scene isn't metric yet."""
    if paths.scale.exists():
        return load_reference(paths.scale).factor(), "user"
    if paths.ingest_meta.exists() and json.loads(paths.ingest_meta.read_text())["track"] == Track.FAST.value:
        # The sensor track is metric because ARKit's poses are, but only if that stage was
        # satisfied with the reconstruction: when bundle adjustment disagrees with the device
        # about where the cameras were or how large the room is, its report downgrades the
        # scene rather than let a navmesh be carved from geometry measured as suspect. No
        # report at all means the stage did not finish.
        report = paths.logs / "sensor_track.json"
        if not report.exists() or json.loads(report.read_text()).get("scale_source") != "sensor":
            return None
        return 1.0, "sensor"
    return None
