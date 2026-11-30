'''	Helpers for SimpleITK imaging volumes: the geometry of a volume (center, empty copies, slice positions
	and orientation), copies of a volume resampled to another grid (`resample_image`) and the DICOM
	datasets of a resampled copy written as a derived series of the source (`resampled_volume_slices`).
	`sonador3d_imaging.tasks` uploads such a series to Sonador.

	The pixel data helpers (stored pixel representation, compression, lossy history, private blocks) are
	those of the Sonador IO client, `sonador.imaging.helpers.pixeldata`.
'''
import copy, datetime, logging
from collections import namedtuple

import numpy as np
import SimpleITK as sitk

from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.uid import generate_uid

from client.utils.object import pick

from sonador.apisettings import DCM_DATE_STRFORMAT, DCM_TIME_STRFORMAT, DCM_MODALITY_CT, \
	DCMHEADER_SOP_CLASS_UID, DCMHEADER_SOP_INSTANCE_UID, DCMHEADER_SERIES_INSTANCE_UID, DCMHEADER_SERIES_NUMBER, \
		DCMHEADER_SERIES_DESCRIPTION, DCMHEADER_SERIES_DATE, DCMHEADER_SERIES_TIME, DCMHEADER_MODALITY, \
		DCMHEADER_INSTANCE_NUMBER, DCMHEADER_IMAGE_TYPE, DCMHEADER_FRAME_OF_REFERENCE_UID, \
	DCMHEADER_IMAGE_POSITION_PATIENT, DCMHEADER_IMAGE_ORIENTATION_PATIENT, DCMHEADER_PIXEL_SPACING, \
		DCMHEADER_SLICE_THICKNESS, DCMHEADER_SLICE_LOCATION, \
	DCMHEADER_BITS_STORED, DCMHEADER_HIGH_BIT, DCMHEADER_MEDIA_STORAGE_SOP_INSTANCE_UID, \
	DCMHEADER_MANUFACTURER, DCMHEADER_SOFTWARE_VERSIONS, DCMHEADER_DERIVATION_DESCRIPTION, \
	DCMHEADER_SR_REF_SERIES_SEQ, DCMHEADER_SR_SOURCE_IMAGE_SEQ, DCMHEADER_SR_SOP_CLASS_UID, DCMHEADER_SR_REF_INSTANCE_UID, \
	DCM_IMAGE_TYPE_DERIVED, DCM_IMAGE_TYPE_SECONDARY
from sonador.apisettings.image import DCMHEADER_RESCALE_INTERCEPT, DCMHEADER_RESCALE_SLOPE, DCMHEADER_RESCALE_TYPE, \
	DCM_RESCALE_TYPE_HU, DCMHEADER_SPACING_BETWEEN_SLICES, DCMHEADER_DERIVATION_CODE_SEQUENCE, \
	DCMHEADER_PURPOSE_OF_REFERENCE_CODE_SEQUENCE, DCM_DERIVATION_SPATIAL_RESAMPLING, DCM_PURPOSE_SOURCE_IMAGE_PROCESSING, \
	DCM_SOP_CLASS_REQUIRED_HEADERS, DCM_TRANSFER_SYNTAX_LOSSY_METHODS, DCM_RESCALE_OVERFLOW_ADAPT
from sonador.helpers import srcode2dataset
from sonador.imaging.orthanc import ImagingSeries
from sonador.imaging.orthanc.base import ImageCoord
from sonador.imaging.helpers.conversion import array2dcmimg
from sonador.imaging.helpers.imagetype import dcm_image_type
from sonador.imaging.helpers.pixeldata import PixelRepresentation, dcm_pixel_representation, dcm_stored_pixel_container, \
	dcm_stored_pixel_values, dcm_lossy_compression_history, dcm_compression_transfer_syntax, dcm_compression_backends, \
	dcm_supported_compressions, dcm_select_compression_backend, dcm_check_compression_sop_class, \
	dcm_check_compression_representation, dcm_encode_pixel_data, dcm_copy_private_blocks

from .apisettings import DCM_VOLUME_LEFT_POSTERIOR_SUPERIOR, \
	SITK_META_SOP_CLASS_UID, SITK_META_SOP_INSTANCE_UID, SITK_META_IMAGE_POSITION_PATIENT, SITK_INTERPOLATOR_LABELS, \
	DCM_IMAGE_TYPE_RESAMPLED, RESAMPLED_VOLUME_MANUFACTURER, RESAMPLED_VOLUME_SOFTWARE_VERSIONS_TEMPLATE, \
	RESAMPLED_VOLUME_SOURCE_HEADERS, RESAMPLED_VOLUME_TYPE2_HEADERS, RESAMPLED_VOLUME_IMAGE_TYPE_VALUE3, \
	RESAMPLED_VOLUME_ANTIALIAS_KERNEL_WIDTH, \
	RESAMPLED_VOLUME_COMPRESSION_DEFAULT

logger = logging.getLogger(__name__)


def imagevolume_center(img: sitk.Image):
	'''	return the physical center point of the provided image
	'''
	width, height, depth = img.GetSize()
	return ImageCoord(*img.TransformIndexToPhysicalPoint((
		int(np.ceil(width/2)),
		int(np.ceil(height/2)),
		int(np.ceil(depth/2)))))


def init_empty_image(img: sitk.Image, direction=None, origin=None, spacing=None, dtype=None):
	'''	Create an empty SimpleITK.Image instance with the same parameters as the provided input.
	'''
	# Retrieve size, direction, and origin
	isize = img.GetSize()
	direction = direction or img.GetDirection()
	origin = origin or img.GetOrigin()
	spacing = spacing or img.GetSpacing()

	# Initialize image
	empty_img = sitk.Image(isize[0], isize[1], isize[2], dtype or img.GetPixelIDValue())
	empty_img.SetDirection(direction)
	empty_img.SetOrigin(origin)
	empty_img.SetSpacing(spacing)

	return empty_img


# Grid of a volume: voxel counts, spacing (mm), origin and direction (row-major 3x3)
ImageGrid = namedtuple('ImageGrid', ('size', 'spacing', 'origin', 'direction'))

# Source instance of an imaging volume: SOP class and instance UIDs, ImagePositionPatient and the
# position projected on the slice normal
SourceSlice = namedtuple('SourceSlice', ('sop_class_uid', 'sop_instance_uid', 'position', 'z'))


def sitk_image(img):
	'''	SimpleITK image of the input: a SimpleITK.Image, or an object whose `volume` attribute holds one
		(SonadorImagingVolume).

		@returns SimpleITK.Image
	'''
	if isinstance(img, sitk.Image):
		return img

	volume = getattr(img, 'volume', None)
	if isinstance(volume, sitk.Image):
		return volume

	raise TypeError('Invalid image: %s. A SimpleITK.Image or an imaging volume holding a SimpleITK.Image is required.'
		% type(img).__name__)


def _vector3(value, dtype, label):
	'''	Three component vector from a scalar (repeated) or a sequence of three positive values
	'''
	if isinstance(value, (int, float, np.integer, np.floating)):
		value = (value, value, value)

	value = np.array(tuple(value), dtype=dtype)
	if value.shape != (3,):
		raise ValueError('Invalid %s: %s. A scalar or three values (x, y, z) are required.' % (label, str(value)))
	if np.any(value <= 0):
		raise ValueError('Invalid %s: %s. Values must be positive.' % (label, str(value)))

	return value


def _point_array(point):
	'''	numpy array of a point given as an ImageCoord (iterable, no length) or a sequence of three numbers
	'''
	return np.array(tuple(point), dtype=float)


def _tag_point(value):
	'''	ImageCoord from a DICOM point: a multi-value string ('x\\y\\z'), a sequence of three numbers or an
		ImageCoord. None when the value cannot be parsed.
	'''
	if value is None:
		return None

	if isinstance(value, str):
		value = value.replace(',', '\\').split('\\')

	try:
		coords = tuple(float(v) for v in value)
	except (TypeError, ValueError):
		return None

	return ImageCoord(*coords) if len(coords) == 3 else None


def image_resample_grid(img, size=None, spacing=None):
	'''	Grid of a resampled copy of a volume: the voxel count, spacing, origin and direction of a copy that
		covers the extent of the source on a different grid (exactly for `size`, rounded up to whole voxels
		for `spacing`). Exactly one of `size` and `spacing` must be provided.

		* `size`: voxel count per axis, a cube of equal counts when an int is given. The spacing of each
		  axis is its extent divided by the count (anisotropic): 512 for a 512 x 512 x 1299 scan at
		  0.68 x 0.68 x 0.5 mm gives 512 x 512 x 512 voxels of 0.68 x 0.68 x 1.27 mm.
		* `spacing`: voxel size per axis, isotropic when a float is given. The count is the number of
		  voxels needed to cover the extent (rounded up), so the copy extends past the source by less than
		  a voxel along each axis whose extent is not a multiple of the spacing.

		The origin moves by half the change in spacing along each axis so that the outer edge of the first
		voxel of both grids coincides (DICOM positions are voxel centers). The direction is kept.

		@input img (SimpleITK.Image or SonadorImagingVolume): source volume
		@input size (int or three ints, default=None): voxel count per axis (x, y, z)
		@input spacing (float or three floats, default=None): voxel size per axis in mm (x, y, z)

		@returns ImageGrid: (size, spacing, origin, direction)
		@raises ValueError for a volume that is not 3D, and unless exactly one of `size` and `spacing` is given
	'''
	img = sitk_image(img)
	if img.GetDimension() != 3:
		raise ValueError('Invalid image: a resample grid can only be created for a 3D volume (%dD provided).'
			% img.GetDimension())
	if (size is None) == (spacing is None):
		raise ValueError('Provide either the size or the spacing of the resample grid, not both.')

	src_spacing = np.array(img.GetSpacing(), dtype=float)
	extent = np.array(img.GetSize(), dtype=float) * src_spacing

	if size is not None:
		size = _vector3(size, int, 'grid size')
		spacing = extent / size
	else:
		spacing = _vector3(spacing, float, 'grid spacing')
		size = np.maximum(1, np.ceil(extent / spacing - 1e-6)).astype(int)

	direction = np.array(img.GetDirection(), dtype=float).reshape((3, 3))
	origin = np.array(img.GetOrigin(), dtype=float) + direction.dot((spacing - src_spacing) / 2.0)

	return ImageGrid(
		tuple(int(v) for v in size), tuple(float(v) for v in spacing),
		tuple(float(v) for v in origin), tuple(float(v) for v in direction.ravel()))


def image_grid(img):
	'''	Grid (size, spacing, origin, direction) of an existing volume.

		@input img (SimpleITK.Image or SonadorImagingVolume): the volume
		@returns ImageGrid
	'''
	img = sitk_image(img)
	return ImageGrid(tuple(img.GetSize()), tuple(img.GetSpacing()), tuple(img.GetOrigin()), tuple(img.GetDirection()))


def image_grid_size_label(size):
	'''	Label of a grid size: the voxel count of a cube ("512"), else the counts per axis ("512x512x300").

		@input size (three ints): voxel count per axis
		@returns str
	'''
	size = tuple(int(v) for v in size)
	return '%d' % size[0] if len(set(size)) == 1 else 'x'.join(str(v) for v in size)


def antialias_sigma(src_spacing, dst_spacing):
	'''	Gaussian sigma (mm) per axis that limits aliasing when a volume is resampled to a coarser grid: half
		the reduction factor less one, in source voxels ((f - 1) / 2 x source spacing, the scikit-image
		anti-aliasing rule), and 0 for axes that are not coarsened.

		@input src_spacing (three floats): spacing of the source (mm)
		@input dst_spacing (three floats): spacing of the target grid (mm)
		@returns tuple of three floats
	'''
	src = np.array(src_spacing, dtype=float)
	dst = np.array(dst_spacing, dtype=float)

	return tuple(float(max(0.0, (f - 1.0) / 2.0) * s) for f, s in zip(dst / src, src))


def resample_image(img, size=None, spacing=None, grid=None, interpolator=sitk.sitkLinear, antialias=True,
		default_value=None, output_pixel_type=None, antialias_kernel_width=RESAMPLED_VOLUME_ANTIALIAS_KERNEL_WIDTH):
	'''	Copy of a volume resampled to the grid of `image_resample_grid(img, size, spacing)` (or to `grid`):
		the extent of the source on fewer (or more) voxels (exactly the extent for a size-based grid, up to
		one voxel more for a spacing-based grid, whatever `grid` describes otherwise). The copy keeps the
		direction, frame of reference and intensity units of the source; the samples are filtered and
		interpolated, so individual values differ from the source.

		@input img (SimpleITK.Image or SonadorImagingVolume): source volume
		@input size (int or three ints, default=None): voxel count of the copy, see `image_resample_grid`
		@input spacing (float or three floats, default=None): voxel size of the copy, see `image_resample_grid`
		@input grid (ImageGrid, default=None): grid of the copy; replaces `size` and `spacing`
		@input interpolator (SimpleITK interpolator, default=sitkLinear): interpolation of the samples
		@input antialias (bool, default=True): smooth the source with a Gaussian (`antialias_sigma`) before
			it is sampled on a coarser grid; axes that are not coarsened are left alone. The smoothing keeps
			the pixel type of the source.
		@input default_value (number, default=minimum of the source): value of the voxels outside the source
		@input output_pixel_type (SimpleITK pixel id, default=pixel type of the source)
		@input antialias_kernel_width (int): largest kernel (voxels) of the anti-aliasing Gaussian

		@returns SimpleITK.Image
	'''
	img = sitk_image(img)
	grid = grid or image_resample_grid(img, size=size, spacing=spacing)

	# Voxels outside of the source take the lowest value of the source (air for CT)
	if default_value is None:
		default_value = image_intensity_range(img)[0]

	# Limit aliasing along the axes that are coarsened
	source = img
	if antialias:
		sigma = antialias_sigma(img.GetSpacing(), grid.spacing)
		if any(s > 0 for s in sigma):
			source = sitk.DiscreteGaussian(img, variance=[s*s for s in sigma],
				maximumKernelWidth=antialias_kernel_width, useImageSpacing=True)

	# Reference image which defines the output grid
	reference = sitk.Image(list(grid.size), img.GetPixelIDValue())
	reference.SetSpacing(grid.spacing)
	reference.SetOrigin(grid.origin)
	reference.SetDirection(grid.direction)

	return sitk.Resample(source, reference, sitk.Transform(), interpolator, float(default_value),
		output_pixel_type if output_pixel_type is not None else img.GetPixelIDValue())


def image_intensity_range(img):
	'''	Smallest and largest intensity of a volume.

		@input img (SimpleITK.Image or SonadorImagingVolume): the volume
		@returns tuple (float, float): (minimum, maximum)
	'''
	mmfilter = sitk.MinimumMaximumImageFilter()
	mmfilter.Execute(sitk_image(img))
	return float(mmfilter.GetMinimum()), float(mmfilter.GetMaximum())


def image_orientation_patient(img):
	'''	ImageOrientationPatient of the slices of a volume: the direction cosines of the first row (x axis of
		the volume) followed by those of the first column (y axis), read from the direction matrix.

		@returns list of six floats
	'''
	direction = np.array(sitk_image(img).GetDirection(), dtype=float).reshape((3, 3))
	return [float(v) for v in np.concatenate((direction[:, 0], direction[:, 1]))]


def image_slice_normal(img):
	'''	Unit normal of the slices of a volume (direction of the z axis)

		@returns numpy.ndarray of three floats
	'''
	return np.array(sitk_image(img).GetDirection(), dtype=float).reshape((3, 3))[:, 2]


def image_slice_positions(img):
	'''	ImagePositionPatient of every slice of a volume: the physical point of the voxel (0, 0, k), the center
		of the first voxel transmitted of slice k.

		@returns list of ImageCoord
	'''
	img = sitk_image(img)
	return [ImageCoord(*img.TransformIndexToPhysicalPoint((0, 0, k))) for k in range(img.GetDepth())]


def imaging_volume_source_slices(ivolume, normal=None, sop_class_uid=None):
	'''	Source instances of an imaging volume, one entry per slice of its series, ordered along the slice
		normal: SOP class and instance UIDs, ImagePositionPatient and the position projected on the normal.

		The entries are read from the metadata of the series reader when the volume was loaded by
		`SonadorImagingVolume.fectch_volume` (no request), else from the Orthanc main tags of the
		instances of the series (ImagePositionPatient, SOPInstanceUID; one request for the instance list,
		plus one request per instance whose main tags hold no position).

		@input ivolume (SonadorImagingVolume): imaging volume
		@input normal (three floats, default=slice normal of the volume): axis the positions are projected on
		@input sop_class_uid (str, default=None): SOP class of the instances whose class is not recorded in
			the metadata or the main tags

		@returns list of SourceSlice
	'''
	series = getattr(ivolume, 'series', None)
	img = sitk_image(ivolume)
	normal = np.array(normal if normal is not None else image_slice_normal(img), dtype=float)

	entries = []

	# Series reader metadata: one dictionary per file read
	reader = getattr(ivolume, '_reader', None)
	if isinstance(reader, sitk.ImageSeriesReader):
		for k in range(len(reader.GetFileNames())):
			if not (reader.HasMetaDataKey(k, SITK_META_SOP_INSTANCE_UID) and reader.HasMetaDataKey(k, SITK_META_IMAGE_POSITION_PATIENT)):
				entries = []
				break

			position = _tag_point(reader.GetMetaData(k, SITK_META_IMAGE_POSITION_PATIENT).strip())
			if position is None:
				entries = []
				break

			entries.append((
				reader.GetMetaData(k, SITK_META_SOP_CLASS_UID).strip() if reader.HasMetaDataKey(k, SITK_META_SOP_CLASS_UID) else None,
				reader.GetMetaData(k, SITK_META_SOP_INSTANCE_UID).strip(), position))

	# Orthanc instance main tags
	if not entries and series is not None:
		for inst in series.slices_collection:
			position = _tag_point(inst.dicomdata.get(DCMHEADER_IMAGE_POSITION_PATIENT))
			if position is None:
				position = _tag_point(inst.image_position_patient)
			if position is None:
				logger.warning('series=%s instance=%s: no ImagePositionPatient, the instance is left out of the source references'
					% (getattr(series, 'pk', None), getattr(inst, 'pk', None)))
				continue

			entries.append((inst.sop_class_uid, inst.sop_instance_uid, position))

	slices = [
		SourceSlice(cls or sop_class_uid, uid, pos, float(np.dot(_point_array(pos), normal)))
		for cls, uid, pos in entries if uid]

	return sorted(slices, key=lambda s: s.z)


def source_slice_pitch(source_slices, default=None):
	'''	Distance between consecutive source slices along the normal: the median spacing of the sorted
		positions, `default` when fewer than two slices are available.

		@returns float or None
	'''
	zs = np.array([s.z for s in source_slices], dtype=float)
	if len(zs) < 2:
		return default

	return float(np.median(np.abs(np.diff(np.sort(zs)))))


def source_slice_references(source_slices, z, thickness, pitch, purpose=DCM_PURPOSE_SOURCE_IMAGE_PROCESSING):
	'''	SourceImageSequence of a resampled slice: the source slices whose extent along the normal
		([z - pitch/2, z + pitch/2]) overlaps the extent of the resampled slice ([z - thickness/2, z + thickness/2]),
		each with the purpose of reference "Source image for image processing operation".

		@input source_slices (iterable of SourceSlice): source slices sorted along the normal
		@input z (float): position of the resampled slice on the normal
		@input thickness (float): thickness of the resampled slice (its spacing along the normal)
		@input pitch (float): distance between source slices along the normal
		@input purpose (highdicom Code, default=Source image for image processing operation)

		@returns pydicom.sequence.Sequence
	'''
	zs = np.array([s.z for s in source_slices], dtype=float)
	within = np.abs(zs - float(z)) <= (float(thickness) + float(pitch or 0)) / 2.0 + 1e-6

	items = []
	for idx in np.nonzero(within)[0]:
		src = source_slices[int(idx)]

		item = Dataset()
		if src.sop_class_uid:
			setattr(item, DCMHEADER_SR_SOP_CLASS_UID, src.sop_class_uid)
		setattr(item, DCMHEADER_SR_REF_INSTANCE_UID, src.sop_instance_uid)
		setattr(item, DCMHEADER_PURPOSE_OF_REFERENCE_CODE_SEQUENCE, Sequence([srcode2dataset(purpose, omit_empty=True)]))
		items.append(item)

	return Sequence(items)


def resampled_volume_derivation_description(source_uid, source_grid, grid, interpolator=sitk.sitkLinear, antialias=True):
	'''	DerivationDescription of a resampled series: what was resampled from where and how. The physical
		extent of both grids is recorded (equal for a size-based grid, up to one voxel larger for a
		spacing-based grid, arbitrary for a caller-supplied grid or image) rather than claimed.

		@input source_uid (str): SeriesInstanceUID of the source series
		@input source_grid (ImageGrid): grid of the source volume
		@input grid (ImageGrid): grid of the resampled copy
		@input interpolator (SimpleITK interpolator, default=sitkLinear): interpolation used
		@input antialias (bool, default=True): whether the source was smoothed before it was sampled

		@returns str
	'''
	fmt_size = lambda s: 'x'.join(str(int(v)) for v in s)
	fmt_spacing = lambda s: ' x '.join('%.4g' % float(v) for v in s)
	fmt_extent = lambda g: ' x '.join('%.4g' % (float(n) * float(s)) for n, s in zip(g.size, g.spacing))

	return ('Volume %s voxels (%s mm, extent %s mm) resampled from series %s (%s voxels, %s mm, extent %s mm) '
		+ 'with SimpleITK %s: %s interpolation%s; same frame of reference') % (
		fmt_size(grid.size), fmt_spacing(grid.spacing), fmt_extent(grid), source_uid,
		fmt_size(source_grid.size), fmt_spacing(source_grid.spacing), fmt_extent(source_grid),
		sitk.Version_VersionString(), SITK_INTERPOLATOR_LABELS.get(interpolator, 'SimpleITK interpolator %s' % interpolator),
		', Gaussian anti-aliasing' if antialias else '')


def resampled_image_type(src_tags=None, sop_class_uid=None):
	'''	Image Type (0008,0008) of a resampled copy: DERIVED and SECONDARY, then the third value of the
		source image, which holds the modality specific term (AXIAL for a CT slice), then RESAMPLED. When
		the source has no third value the term the SOP class requires is written (`RESAMPLED_VOLUME_IMAGE_TYPE_VALUE3`:
		AXIAL for CT Image Storage); a class that requires none gets `DERIVED\\SECONDARY\\RESAMPLED`.

		@input src_tags (dict or pydicom.dataset.Dataset, default=None): headers of the source image
		@input sop_class_uid (str, default=None): SOP class of the instances written

		@returns list of str
	'''
	source = dcm_image_type(src_tags)
	third = source[2] if len(source) > 2 and source[2] else RESAMPLED_VOLUME_IMAGE_TYPE_VALUE3.get(str(sop_class_uid or ''))

	return [DCM_IMAGE_TYPE_DERIVED, DCM_IMAGE_TYPE_SECONDARY] + ([third] if third else []) + [DCM_IMAGE_TYPE_RESAMPLED]


# One slice of a resampled series: InstanceNumber, dataset, ImagePositionPatient, position on the slice
# normal, number of source instances referenced (None when no references are written) and the size in
# bytes of the encoded pixel data
ResampledSlice = namedtuple('ResampledSlice', ('number', 'dataset', 'position', 'z', 'sources', 'encoded_size'))


class ResampledVolumeSeries(object):
	'''	A resampled copy of an imaging volume prepared as a derived DICOM series of its source: the
		resampled image, the headers shared by its instances and the encoding selected. `slices` builds
		the dataset of each slice on demand, so that a caller can save or upload one at a time.

		@property series (sonador.imaging.orthanc.ImagingSeries): the source series
		@property series_uid (str): SeriesInstanceUID of the resampled series
		@property description (str): SeriesDescription
		@property modality (str): Modality
		@property sop_class_uid (str): SOP class of the instances
		@property image (SimpleITK.Image): the resampled volume
		@property grid (ImageGrid): its grid
		@property source_grid (ImageGrid): grid of the source volume
		@property representation (PixelRepresentation): stored pixel representation
		@property transfer_syntax (pydicom UID or None): transfer syntax of the pixel data, None for uncompressed
		@property headers (dict): headers shared by every instance
	'''
	def __init__(self, series, image, grid, source_grid, headers, representation, transfer_syntax, src_tags=None,
			instance_headers=None, source_slices=None, pitch=None, private_source=None, copy_private_creators=None,
			dcm_encoding_plugin=None, dcm_compression_options=None, dcm_encode_options=None, presave_callback=None):
		self.series = series
		self.image = image
		self.grid = grid
		self.source_grid = source_grid
		self.headers = headers
		self.representation = representation
		self.transfer_syntax = transfer_syntax

		self._src_tags = src_tags or {}
		self._instance_headers = instance_headers or {}
		self._source_slices = source_slices or []
		self._pitch = pitch
		self._private_source = private_source
		self._copy_private_creators = copy_private_creators
		self._encoding_plugin = dcm_encoding_plugin
		self._compression_options = dcm_compression_options
		self._encode_options = dcm_encode_options or {}
		self._presave_callback = presave_callback

	@property
	def series_uid(self):
		return self.headers[DCMHEADER_SERIES_INSTANCE_UID]

	@property
	def description(self):
		return self.headers.get(DCMHEADER_SERIES_DESCRIPTION)

	@property
	def modality(self):
		return self.headers.get(DCMHEADER_MODALITY)

	@property
	def sop_class_uid(self):
		return self.headers[DCMHEADER_SOP_CLASS_UID]

	def __len__(self):
		return self.image.GetDepth()

	def slices(self):
		'''	Build the DICOM dataset of every slice of the resampled volume, in order. Each dataset carries
			the series headers, its per-slice geometry (ImagePositionPatient, SliceLocation), the references
			to the source instances its extent overlaps, the pixel data stored with the representation and
			compressed with the transfer syntax, and the private blocks copied from the source. The
			`presave_callback` of the series is invoked with each dataset before it is yielded.

			@returns generator of ResampledSlice
		'''
		normal = image_slice_normal(self.image)

		for k, position in enumerate(image_slice_positions(self.image)):
			slice_hdata = copy.deepcopy(self.headers)
			slice_hdata[DCMHEADER_SOP_INSTANCE_UID] = generate_uid()
			slice_hdata[DCMHEADER_INSTANCE_NUMBER] = k + 1
			slice_hdata[DCMHEADER_IMAGE_POSITION_PATIENT] = [float(v) for v in position]
			slice_z = float(np.dot(_point_array(position), normal))
			slice_hdata[DCMHEADER_SLICE_LOCATION] = slice_z

			slice_sources = None
			if self._source_slices:
				slice_sources = source_slice_references(self._source_slices, slice_z, self.grid.spacing[2], self._pitch)
				slice_hdata[DCMHEADER_SR_SOURCE_IMAGE_SEQ] = slice_sources

			slice_hdata.update(self._instance_headers)

			# Pixel data: rows (y) by columns (x) of slice k, stored with the representation
			stored = dcm_stored_pixel_values(sitk.GetArrayFromImage(self.image[:, :, k]), self.representation)

			dcm_slice = array2dcmimg(stored, dcm_attrs=slice_hdata, dcm_compression=None, **self._encode_options)
			setattr(dcm_slice, DCMHEADER_BITS_STORED, self.representation.bits_stored)
			setattr(dcm_slice, DCMHEADER_HIGH_BIT, self.representation.bits_stored - 1)

			# Compression: the SOP instance UID is kept, lossy syntaxes record their ratio
			encoded_size = dcm_encode_pixel_data(dcm_slice, stored, self.transfer_syntax, self._encoding_plugin, self._compression_options)
			if self.transfer_syntax in DCM_TRANSFER_SYNTAX_LOSSY_METHODS:
				history = dcm_lossy_compression_history(self._src_tags, self.transfer_syntax, stored.nbytes / float(encoded_size or 1))
				for header, value in history.items():
					setattr(dcm_slice, header, value)

			if self._private_source is not None:
				dcm_copy_private_blocks(self._private_source, dcm_slice, self._copy_private_creators)

			if callable(self._presave_callback):
				self._presave_callback(k, dcm_slice, self.image)

			# Identifiers as written: the dataset and its file meta must agree
			slice_uid = str(getattr(dcm_slice, DCMHEADER_SOP_INSTANCE_UID))
			if str(getattr(dcm_slice.file_meta, DCMHEADER_MEDIA_STORAGE_SOP_INSTANCE_UID, '')) != slice_uid:
				setattr(dcm_slice.file_meta, DCMHEADER_MEDIA_STORAGE_SOP_INSTANCE_UID, slice_uid)

			yield ResampledSlice(k + 1, dcm_slice, position, slice_z,
				len(slice_sources) if slice_sources is not None else None, encoded_size)


def resampled_volume_series(ivolume, size=None, spacing=None, grid=None, image=None,
		series_number=None, series_description=None, series_uid=None, series_headers=None, instance_headers=None,
		source_headers=RESAMPLED_VOLUME_SOURCE_HEADERS, required_headers=None, copy_private_creators=None, sopclass_uid=None,
		image_type=None, derivation_description=None, reference_series=True, source_image_references=True,
		interpolator=sitk.sitkLinear, antialias=True, preserve_rescale=True, rescale_overflow=DCM_RESCALE_OVERFLOW_ADAPT,
		dcm_compression=RESAMPLED_VOLUME_COMPRESSION_DEFAULT, dcm_encoding_plugin=None, dcm_compression_options=None,
		dcm_encode_options=None, presave_callback=None):
	'''	Prepare a resampled copy of an imaging volume as a derived DICOM series of its source: the volume is
		resampled to the requested grid (`resample_image`) and the headers of a new series of the same SOP
		class, study and frame of reference as the source are computed. Nothing is uploaded; the datasets
		are built by `ResampledVolumeSeries.slices`.

		Grid. One of `size`, `spacing`, `grid` or an already resampled `image` selects the grid. The series
		is identified by the caller: `series_number` and `series_description` are required.

		Headers. Patient, study, clinical trial and acquisition headers (`source_headers`) are copied from
		the first instance of the source series; the Type 2 headers of the SOP class that the source lacks
		(`required_headers`) are written empty, and its Type 1 headers (`DCM_SOP_CLASS_REQUIRED_HEADERS`)
		with their default. The series receives a new SeriesInstanceUID. Each slice carries the
		ImageOrientationPatient, PixelSpacing, SliceThickness and SpacingBetweenSlices of the grid; the
		Image Type of `resampled_image_type`; DerivationDescription and DerivationCodeSequence (spatial
		resampling); the lossy compression history of the source extended with the encoding; a
		ReferencedSeriesSequence naming the source series and a SourceImageSequence listing the source
		instances whose extent overlaps the slice.

		Pixel values. The copy keeps the intensity units of the source (HU for a CT); the samples are
		filtered and interpolated, so individual values differ from the acquisition. The stored
		representation covers the full intensity range of the copy and is never saturated
		(`dcm_pixel_representation`, `dcm_stored_pixel_container` of the Sonador IO client).

		Encoding. `dcm_compression` selects the transfer syntax (`dcm_compression_transfer_syntax`) and
		`dcm_encoding_plugin` the encoder. An unsupported or unavailable compression, or one the SOP class
		does not allow, raises before anything is resampled; a representation the syntax cannot hold raises
		before any dataset is built.

		Requests. One request for the headers of the first source instance unless cached; with
		`source_image_references` and a volume not loaded by `SonadorImagingVolume.fectch_volume`, one for
		the instance list of the series; with `copy_private_creators`, one for the file of the first instance.

		@input ivolume (SonadorImagingVolume): imaging volume initialized from the source series. Its
			`volume` is the source of the copy and its `series` the source of the headers.
		@input size (int or three ints, default=None): voxel count of the copy, see `image_resample_grid`
		@input spacing (float or three floats, default=None): voxel size of the copy, see `image_resample_grid`
		@input grid (ImageGrid, default=None): grid of the copy; replaces `size` and `spacing`
		@input image (SimpleITK.Image, default=None): copy already resampled (`resample_image`); when
			provided its grid is used and no resampling is performed
		@input series_number (int): SeriesNumber of the resampled series
		@input series_description (str): SeriesDescription of the resampled series
		@input series_uid (str, default=new UID): SeriesInstanceUID of the resampled series
		@input series_headers (dict, default=None): DICOM attributes applied to every instance of the series
			after the computed series headers
		@input instance_headers (dict, default=None): DICOM attributes applied to every instance after the
			per-slice headers
		@input source_headers (iterable of keywords, default=RESAMPLED_VOLUME_SOURCE_HEADERS): headers copied
			from the first instance of the source series
		@input required_headers (iterable of keywords, default=the Type 2 headers of the SOP class in
			RESAMPLED_VOLUME_TYPE2_HEADERS): headers written empty when the source does not provide them
		@input copy_private_creators (iterable of str, default=None): private creators whose blocks are
			copied from the first instance of the source series to every instance (e.g. "ACME PLANNING 1.0")
		@input sopclass_uid (str, default=SOP class of the source)
		@input image_type (list of str, default=`resampled_image_type`): Image Type of the instances
		@input derivation_description (str, default=`resampled_volume_derivation_description`)
		@input reference_series (bool, default=True): write the ReferencedSeriesSequence naming the source series
		@input source_image_references (bool, default=True): write the per-slice SourceImageSequence
		@input interpolator (SimpleITK interpolator, default=sitkLinear): see `resample_image`
		@input antialias (bool, default=True): see `resample_image`
		@input preserve_rescale (bool, default=True): keep the rescale of the source when the intensities fit
		@input rescale_overflow (str, default="adapt"): "adapt" or "raise", see `dcm_pixel_representation`
		@input dcm_compression (pydicom UID, alias or None, default=RLELossless): transfer syntax of the pixel data
		@input dcm_encoding_plugin (str, default=None): a pydicom encoding plugin or "imagecodecs"; None
			uses the first installed backend
		@input dcm_compression_options (dict, default=None): codec parameters, see `dcm_encode_pixel_data`
		@input dcm_encode_options (dict, default=None): extra options of `dcm_encode_filedata`

		@callback presave_callback (callable, default=None): invoked with each dataset before it is
			yielded by `slices`. Signature:
			- k (int): index of the slice in the resampled volume (InstanceNumber k + 1)
			- dcmfile (pydicom.dataset.Dataset): dataset of the slice
			- image (SimpleITK.Image): the resampled volume

		@returns ResampledVolumeSeries
		@raises ValueError for a volume not initialized from an ImagingSeries, a volume that is not a 3D
			scalar volume, a missing or ambiguous grid selector, a missing series number or description, a
			source without SOP class or modality when none is given, and for the compression conditions above
	'''
	series_headers = series_headers or {}
	dcm_encode_options = dict(dcm_encode_options or {})
	dcm_encode_options.setdefault('dcm_implicit_vr', False)

	# Ensure that the imaging volume was initialized from an imaging series
	series = getattr(ivolume, 'series', None)
	if not isinstance(series, ImagingSeries):
		raise ValueError('Unable to prepare resampled series, invalid imaging volume: an imaging volume initialized '
			+ 'from an ImagingSeries resource is required.')

	if series_number is None or not str(series_description or '').strip():
		raise ValueError('Unable to prepare resampled series for series %s: series_number and series_description are required.'
			% series.pk)
	if image is None and grid is None and size is None and spacing is None:
		raise ValueError('Unable to prepare resampled series for series %s: provide the size, the spacing or the grid '
			'of the copy, or the resampled image.' % series.pk)

	# Transfer syntax and encoder, checked before any work is done
	transfer_syntax = dcm_compression_transfer_syntax(dcm_compression)
	dcm_select_compression_backend(transfer_syntax, dcm_encoding_plugin)

	# Headers of the first source instance (one request, cached on the instance); the SOP class of the
	# resampled series must allow the transfer syntax
	src_tags = series.dcm0.tags or {}
	sop_class_uid = str(sopclass_uid or src_tags.get(DCMHEADER_SOP_CLASS_UID) or '')
	if not sop_class_uid:
		raise ValueError('Unable to prepare resampled series for series %s: the source has no SOPClassUID, provide sopclass_uid.'
			% series.pk)
	dcm_check_compression_sop_class(transfer_syntax, sop_class_uid)

	img = sitk_image(ivolume)
	if img.GetDimension() != 3 or img.GetNumberOfComponentsPerPixel() != 1:
		raise ValueError('Unable to prepare resampled series for series %s: a 3D scalar volume is required (%dD, %d components).'
			% (series.pk, img.GetDimension(), img.GetNumberOfComponentsPerPixel()))

	src_grid = image_grid(img)

	# Resample the volume: an explicit size together with an explicit spacing is rejected by image_resample_grid
	if image is not None:
		image = sitk_image(image)
		grid = image_grid(image)
	else:
		grid = grid or image_resample_grid(img, size=size, spacing=spacing)
		logger.info('series=%s: resample %s voxels (%s mm) to %s voxels (%s mm)' % (
			series.pk, 'x'.join(str(v) for v in src_grid.size), ' x '.join('%.4g' % v for v in src_grid.spacing),
			'x'.join(str(v) for v in grid.size), ' x '.join('%.4g' % v for v in grid.spacing)))
		image = resample_image(img, grid=grid, interpolator=interpolator, antialias=antialias)

	# Stored pixel representation covering the intensities of the copy, in the container the SOP class allows,
	# adjusted to the precision of the transfer syntax
	vmin, vmax = image_intensity_range(image)
	representation = dcm_pixel_representation(vmin, vmax, src_tags, preserve_rescale=preserve_rescale, rescale_overflow=rescale_overflow)
	representation = dcm_stored_pixel_container(representation, sop_class_uid)
	representation = dcm_check_compression_representation(transfer_syntax, representation)

	# Series headers: white listed headers of the source, identifiers of the resampled series
	sx_hdata = pick(src_tags, source_headers)
	if required_headers is None:
		required_headers = RESAMPLED_VOLUME_TYPE2_HEADERS.get(sop_class_uid, ())
	for header in required_headers:
		sx_hdata.setdefault(header, None)

	# Type 1 headers of the SOP class: the value of the source when it has one, else the default of the class
	for header, default in DCM_SOP_CLASS_REQUIRED_HEADERS.get(sop_class_uid, {}).items():
		sx_hdata[header] = src_tags.get(header) or default

	modality = src_tags.get(DCMHEADER_MODALITY) or series.modality
	if not modality:
		raise ValueError('Unable to prepare resampled series for series %s: the source has no Modality.' % series.pk)

	sx_hdata[DCMHEADER_SERIES_INSTANCE_UID] = series_uid or generate_uid()
	sx_hdata[DCMHEADER_SERIES_NUMBER] = int(series_number)
	sx_hdata[DCMHEADER_SERIES_DESCRIPTION] = str(series_description).strip()
	sx_hdata[DCMHEADER_MODALITY] = modality
	sx_hdata[DCMHEADER_SOP_CLASS_UID] = sop_class_uid

	# The resampled series shares the frame of reference of the source
	if not sx_hdata.get(DCMHEADER_FRAME_OF_REFERENCE_UID):
		sx_hdata[DCMHEADER_FRAME_OF_REFERENCE_UID] = generate_uid()
		logger.warning('series=%s: no FrameOfReferenceUID on the source series, a new frame of reference %s is used for the resampled series'
			% (series.pk, sx_hdata[DCMHEADER_FRAME_OF_REFERENCE_UID]))

	# Series timestamp
	sx_ts = datetime.datetime.now()
	sx_hdata[DCMHEADER_SERIES_DATE] = sx_ts.strftime(DCM_DATE_STRFORMAT)
	sx_hdata[DCMHEADER_SERIES_TIME] = sx_ts.strftime(DCM_TIME_STRFORMAT)

	# Geometry shared by the slices
	sx_hdata[DCMHEADER_IMAGE_ORIENTATION_PATIENT] = image_orientation_patient(image)
	sx_hdata[DCMHEADER_PIXEL_SPACING] = [float(grid.spacing[1]), float(grid.spacing[0])]
	sx_hdata[DCMHEADER_SLICE_THICKNESS] = float(grid.spacing[2])
	sx_hdata[DCMHEADER_SPACING_BETWEEN_SLICES] = float(grid.spacing[2])

	# Derived image: type, provenance and equipment
	sx_hdata[DCMHEADER_IMAGE_TYPE] = list(image_type) if image_type else resampled_image_type(src_tags, sop_class_uid)
	sx_hdata[DCMHEADER_DERIVATION_DESCRIPTION] = derivation_description or resampled_volume_derivation_description(
		series.series_uid, src_grid, grid, interpolator=interpolator, antialias=antialias)
	sx_hdata[DCMHEADER_DERIVATION_CODE_SEQUENCE] = Sequence([srcode2dataset(DCM_DERIVATION_SPATIAL_RESAMPLING, omit_empty=True)])
	sx_hdata.update(dcm_lossy_compression_history(src_tags, transfer_syntax))
	sx_hdata[DCMHEADER_MANUFACTURER] = RESAMPLED_VOLUME_MANUFACTURER
	sx_hdata[DCMHEADER_SOFTWARE_VERSIONS] = RESAMPLED_VOLUME_SOFTWARE_VERSIONS_TEMPLATE % {'sitk': sitk.Version_VersionString()}

	if reference_series:
		sx_ref = Dataset()
		setattr(sx_ref, DCMHEADER_SERIES_INSTANCE_UID, series.series_uid)
		sx_hdata[DCMHEADER_SR_REF_SERIES_SEQ] = Sequence([sx_ref])

	# Pixel value rescale of the stored representation
	sx_hdata[DCMHEADER_RESCALE_INTERCEPT] = representation.intercept
	sx_hdata[DCMHEADER_RESCALE_SLOPE] = representation.slope
	rescale_type = src_tags.get(DCMHEADER_RESCALE_TYPE) or (DCM_RESCALE_TYPE_HU if modality == DCM_MODALITY_CT else None)
	if rescale_type:
		sx_hdata[DCMHEADER_RESCALE_TYPE] = rescale_type

	sx_hdata.update(series_headers)

	# Source instances referenced by the slices
	source_slices, pitch = [], None
	if source_image_references:
		source_slices = imaging_volume_source_slices(ivolume, normal=image_slice_normal(image), sop_class_uid=sx_hdata[DCMHEADER_SOP_CLASS_UID])
		pitch = source_slice_pitch(source_slices, default=float(src_grid.spacing[2]))
		if not source_slices:
			logger.warning('series=%s: no source instance positions available, the resampled slices carry no SourceImageSequence' % series.pk)

	# Private blocks copied from the first source instance
	private_source = series.dcm0.dcmfile(cache=True) if copy_private_creators else None

	return ResampledVolumeSeries(series, image, grid, src_grid, sx_hdata, representation, transfer_syntax, src_tags=src_tags,
		instance_headers=instance_headers, source_slices=source_slices, pitch=pitch, private_source=private_source,
		copy_private_creators=copy_private_creators, dcm_encoding_plugin=dcm_encoding_plugin,
		dcm_compression_options=dcm_compression_options, dcm_encode_options=dcm_encode_options, presave_callback=presave_callback)


# Former names. The pixel data helpers are those of `sonador.imaging.helpers.pixeldata`; the encoders that
# upload a series are in `sonador3d_imaging.tasks` and resolved on first use.

DisplayImageGrid = ImageGrid
DisplayPixelRepresentation = PixelRepresentation
display_image_grid = image_resample_grid
resample_display_image = resample_image
display_volume_size_label = image_grid_size_label
display_volume_derivation_description = resampled_volume_derivation_description
stored_pixel_container = dcm_stored_pixel_container
stored_pixel_values = dcm_stored_pixel_values
lossy_compression_history = dcm_lossy_compression_history
display_compression_transfer_syntax = dcm_compression_transfer_syntax
display_compression_backends = dcm_compression_backends
supported_display_compressions = dcm_supported_compressions
check_compression_sop_class = dcm_check_compression_sop_class
check_compression_representation = dcm_check_compression_representation
encode_display_pixel_data = dcm_encode_pixel_data
copy_private_blocks = dcm_copy_private_blocks


def display_pixel_representation(display, src_tags=None, preserve_rescale=True, rescale_overflow=DCM_RESCALE_OVERFLOW_ADAPT,
		max_bits=16):
	'''	Stored pixel representation that covers the intensities of a volume: `dcm_pixel_representation` of
		the Sonador IO client for the intensity range of the volume.

		@input display (SimpleITK.Image or SonadorImagingVolume): the volume
		@input src_tags (dict, default=None): headers of the first instance of the source series
		@input preserve_rescale (bool, default=True): keep the rescale of the source when possible
		@input rescale_overflow (str, default="adapt"): "adapt" or "raise"
		@input max_bits (int, default=16): largest BitsStored of the stored values

		@returns PixelRepresentation
	'''
	vmin, vmax = image_intensity_range(display)
	return dcm_pixel_representation(vmin, vmax, src_tags, preserve_rescale=preserve_rescale, rescale_overflow=rescale_overflow,
		max_bits=max_bits)


_TASKS = ('dcm_encode_resampled_volume', 'dcm_encode_resampled_volumes', 'dcm_encode_display_volume')


def __getattr__(name):
	if name in _TASKS:
		from . import tasks
		return getattr(tasks, name)
	raise AttributeError('module %r has no attribute %r' % (__name__, name))
