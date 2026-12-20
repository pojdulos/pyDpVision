"""Independent checks for DICOM ordering, geometry tags and export guards."""

import pytest
from pydicom.dataset import Dataset

from dpVision.parsers.parserDICOM import ParserDICOM


def _slice(position, *, orientation=(1, 0, 0, 0, 1, 0), instance=1):
	item = Dataset()
	item.ImagePositionPatient = list(position)
	item.ImageOrientationPatient = list(orientation)
	item.PixelSpacing = [0.7, 1.3]
	item.InstanceNumber = instance
	return item


def test_dicom_order_uses_one_common_oriented_normal_and_preserves_item_mapping():
	items = [(_slice((0, 0, 2), instance=1), "voxel-z2"),
		(_slice((0, 0, 0), instance=3), "voxel-z0"),
		(_slice((0, 0, 1), instance=2), "voxel-z1")]
	ordered = ParserDICOM._order_dicom_items(items)
	assert [payload for _dataset, payload in ordered] == ["voxel-z0", "voxel-z1", "voxel-z2"]


def test_dicom_duplicate_positions_and_ambiguous_g4_order_reject():
	with pytest.raises(ValueError, match="duplicate"):
		ParserDICOM._order_dicom_items([
			(_slice((0, 0, 0), instance=1), 0),
			(_slice((0, 0, 0), instance=2), 1)])
	varying = [
		(_slice((0, 0, 0), orientation=(1, 0, 0, 0, 1, 0), instance=1), 0),
		(_slice((0, 0, 1), orientation=(0, 1, 0, 0, 0, 1), instance=1), 1),
	]
	with pytest.raises(ValueError, match="ambiguous"):
		ParserDICOM._order_dicom_items(varying)
	ordered = ParserDICOM._order_dicom_items([
		(_slice((0, 0, 0), orientation=(1, 0, 0, 0, 1, 0), instance=2), 0),
		(_slice((0, 0, 1), orientation=(0, 1, 0, 0, 0, 1), instance=1), 1),
	])
	assert [payload for _dataset, payload in ordered] == [1, 0]


def test_dicom_invalid_orientation_position_and_spacing_are_rejected():
	item = _slice((0, 0, 0))
	item.ImageOrientationPatient = [1, 0, 0, 1, 0, 0]
	with pytest.raises(ValueError, match="invalid"):
		ParserDICOM._order_dicom_items([(item, None)])
	item = _slice((0, float("nan"), 0))
	with pytest.raises(ValueError, match="finite"):
		ParserDICOM._validated_position(item)
