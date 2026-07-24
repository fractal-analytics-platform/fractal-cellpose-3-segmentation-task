from pathlib import Path

import numpy as np
import pytest
from fractal_tasks_utils.segmentation import IteratorConfig
from fractal_tasks_utils.segmentation._models import MaskingConfig
from ngio import ChannelSelectionModel, create_synthetic_ome_zarr

from fractal_cellpose_3_segmentation_task.cellpose_segmentation_task import (
    cellpose_segmentation_task,
)

# 2D shapes with different axis configurations.
# Expected object counts are determined empirically by running Cellpose 3
# (cyto3, diameter=30) on the synthetic OME-Zarr data.
# Set to None to skip count assertion; recalibrate after running the tests.
_SHAPES = [
    ((64, 64), "yx", 5),
    ((1, 64, 64), "cyx", 5),
    ((3, 64, 64), "cyx", 5),  # The count is independent of the number of channels.
    ((4, 64, 64), "tyx", 20),  # The count is multiplied by number of timepoints.
    ((3, 1, 64, 64), "czyx", 5),  # Adding z singleton shouldn't change the results.
    ((1, 3, 64, 64), "tcyx", 5),  # Adding t singleton shouldn't change the results.
    ((2, 10, 128, 128), "czyx", 13),
]

_SHAPES_MASKED = [
    ((128, 128), "yx", 13),
]

_SHAPES_TWO_CHANNELS = [
    ((3, 64, 64), "cyx", 5),
    ((3, 1, 64, 64), "czyx", 5),  # Adding z singleton shouldn't change the results.
    ((1, 3, 64, 64), "tcyx", 5),  # Adding t singleton shouldn't change the results.
    ((2, 10, 128, 128), "czyx", 16),  # More objects than for a single-channel run
]


@pytest.mark.parametrize("shape, axes, expected_objects", _SHAPES)
def test_cellpose_segmentation_task(
    tmp_path: Path,
    shape: tuple[int, ...],
    axes: str,
    expected_objects: int,
):
    """Base test for the Cellpose segmentation task."""
    test_data_path = tmp_path / "data.zarr"

    if "c" in axes:
        num_channels = shape[axes.index("c")]
    else:
        num_channels = 1
    channel_labels = [f"DAPI_{i}" for i in range(num_channels)]

    ome_zarr = create_synthetic_ome_zarr(
        store=test_data_path,
        shape=shape,
        channels_meta=channel_labels,
        overwrite=False,
        axes_names=axes,
    )
    channel_1 = ChannelSelectionModel(identifier="DAPI_0", mode="label")

    cellpose_segmentation_task(
        zarr_url=str(test_data_path),
        channel_1=channel_1,
        model_type="cyto3",
        overwrite=True,
    )

    expected_label = "DAPI_0_cellpose_segmented"
    assert expected_label in ome_zarr.list_labels()

    label = ome_zarr.get_label(expected_label)
    label_data = label.get_as_numpy()
    # Cellpose finds objects in the first channel, independent of axis setup.

    assert np.max(label_data) == expected_objects


@pytest.mark.parametrize("shape, axes, expected_objects", _SHAPES_MASKED)
def test_cellpose_segmentation_task_masked(
    tmp_path: Path,
    shape: tuple[int, ...],
    axes: str,
    expected_objects: int,
):
    """Test the Cellpose segmentation task with a masking configuration."""
    test_data_path = tmp_path / "data.zarr"

    if "c" in axes:
        num_channels = shape[axes.index("c")]
    else:
        num_channels = 1
    channel_labels = [f"DAPI_{i}" for i in range(num_channels)]

    ome_zarr = create_synthetic_ome_zarr(
        store=test_data_path,
        shape=shape,
        channels_meta=channel_labels,
        overwrite=False,
        axes_names=axes,
    )
    channel_1 = ChannelSelectionModel(identifier="DAPI_0", mode="label")

    iter_config = IteratorConfig(
        masking=MaskingConfig(masking_source="Label Name", identifier="nuclei_mask"),
    )
    cellpose_segmentation_task(
        zarr_url=str(test_data_path),
        channel_1=channel_1,
        model_type="cyto3",
        overwrite=True,
        label_name="{channel_identifier}_cellpose_segmented_masked",
        iterator_configuration=iter_config,
    )

    expected_label = "DAPI_0_cellpose_segmented_masked"
    assert expected_label in ome_zarr.list_labels()

    label = ome_zarr.get_label(expected_label)
    label_data = label.get_as_numpy()
    assert np.max(label_data) == expected_objects

    # Masked segmentation reduces the object count vs the unmasked run.
    cellpose_segmentation_task(
        zarr_url=str(test_data_path),
        channel_1=channel_1,
        model_type="cyto3",
        overwrite=True,
    )
    unmasked_label = "DAPI_0_cellpose_segmented"
    unmasked_data = ome_zarr.get_label(unmasked_label).get_as_numpy()
    assert np.max(unmasked_data) > np.max(label_data)


@pytest.mark.parametrize("shape, axes, expected_objects", _SHAPES_TWO_CHANNELS)
def test_cellpose_segmentation_two_channels(
    tmp_path: Path,
    shape: tuple[int, ...],
    axes: str,
    expected_objects: int,
) -> None:
    """Test the Cellpose segmentation task with two channels."""
    # shape = (2, 1, 64, 64)
    # axes = "czyx"
    test_data_path = tmp_path / "data.zarr"

    channel_labels = [f"DAPI_{i}" for i in range(shape[axes.index("c")])]

    ome_zarr = create_synthetic_ome_zarr(
        store=test_data_path,
        shape=shape,
        channels_meta=channel_labels,
        overwrite=False,
        axes_names=axes,
    )
    channel_1 = ChannelSelectionModel(identifier="DAPI_0", mode="label")
    channel_2 = ChannelSelectionModel(identifier="DAPI_1", mode="label")

    cellpose_segmentation_task(
        zarr_url=str(test_data_path),
        channel_1=channel_1,
        channel_2=channel_2,
        model_type="cyto3",
        overwrite=True,
    )

    expected_label = "DAPI_0_cellpose_segmented"
    assert expected_label in ome_zarr.list_labels()

    label = ome_zarr.get_label(expected_label)
    label_data = label.get_as_numpy()

    assert np.max(label_data) == expected_objects
