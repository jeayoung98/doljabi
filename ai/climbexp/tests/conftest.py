"""Synthetic inputs and a deterministic pose double for orchestration tests."""
import pytest

from climbexp.config import load_config
from climbexp.pose import missing_pose_rows
from climbexp.sample import create_sample


@pytest.fixture
def sample(tmp_path):
    """Eight VFR frames with a native manual-hold annotation."""
    return create_sample(tmp_path)


@pytest.fixture
def config(tmp_path, sample):
    """Small CPU test configuration with manual priority over an invalid weight path."""
    value = load_config()
    value["paths"]["output_dir"] = str(tmp_path / "processed")
    value["holds"]["manual_path"] = str(sample[1])
    value["holds"]["weights"] = "deliberately-missing.pt"
    value["holds"]["segmenter"]["enabled"] = False
    return value


class MissingPose:
    """Explicit fake detector; integration tests separately use the actual model."""
    def __init__(self, config):
        pass

    def process(self, image, frame_idx, timestamp_ms):
        return missing_pose_rows(frame_idx, timestamp_ms), []

    def close(self):
        pass
