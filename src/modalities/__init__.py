"""Map each supported dataset to its preprocessing and scoring protocol."""

from ..datasets.image import CLASSES
from .image import Image
from .pointcloud import PointCloud
from .timeseries import TimeSeries
from .video import Video

MODALITIES = {
    "image": Image,
    "video": Video,
    "timeseries": TimeSeries,
    "pointcloud": PointCloud,
}
DATASETS = {
    **dict.fromkeys(CLASSES, "image"),
    "hr_stc": "video",
    "hr_ubn": "video",
    "smd": "timeseries",
    "ucr": "timeseries",
    "real3d_ad": "pointcloud",
    "anomalyshape": "pointcloud",
}
