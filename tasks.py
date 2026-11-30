'''	Tasks that create DICOM data from imaging volumes and upload it to Sonador: a resampled copy of a
	volume written as a derived series of its source (`dcm_encode_resampled_volume`). The datasets are
	built by `sonador3d_imaging.helpers.resampled_volume_series`; the tasks upload them to the imaging
	server of the source series and describe what was created in a header cache.
'''
import logging
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

from sonador.apisettings import DicomMetaKey, DicomMeta, IMAGING_SERVER_RESOURCE_SERIES, IMAGING_SERVER_RESOURCE_IMAGE, \
	DCMHEADER_SOP_INSTANCE_UID, DCMHEADER_SERIES_INSTANCE_UID

import SimpleITK as sitk

from sonador.apisettings.image import DCM_RESCALE_OVERFLOW_ADAPT

from .apisettings import RESAMPLED_VOLUME_SOURCE_HEADERS, RESAMPLED_VOLUME_COMPRESSION_DEFAULT
from .helpers import resampled_volume_series

logger = logging.getLogger(__name__)


def dcm_encode_resampled_volume(ivolume, dry_run=False, hcache=None, tpool=None, threads=4, **kwargs):
	'''	Create a resampled series from an imaging volume and upload it to the imaging server of the source
		series: the volume is resampled and prepared as a derived series (`resampled_volume_series`), and
		each slice is encoded and uploaded. Encoding runs in the calling thread, uploads on a thread pool
		with a bounded number of pending transfers, so that the encoded slices of a large volume are not
		all held in memory.

		@input ivolume (SonadorImagingVolume): imaging volume initialized from the source series
		@input dry_run (bool, default=False): when True the slices are encoded but not uploaded
		@input hcache (OrderedDict, default=new): header cache the study and series metadata are added to
		@input tpool (ThreadPoolExecutor, default=new pool of `threads` workers): pool the uploads run on
		@input threads (int, default=4): workers of the pool created when `tpool` is not given
		@input kwargs: the options of `resampled_volume_series`: the grid (`size`, `spacing`, `grid` or
			`image`), the required `series_number` and `series_description`, headers, references,
			resampling, pixel representation and compression

		@returns OrderedDict: metadata of the uploaded data keyed by DicomMetaKey: the study and the
			resampled series, whose DicomMeta `attrs` hold the resampled image (`image`), its grid (`grid`),
			the source series key (`source`), the transfer syntax (`transfer_syntax`), the stored pixel
			representation (`representation`), `dry_run` and the instances (`instances`, DicomMeta per
			slice keyed by the SOPInstanceUID written to the file)
		@raises ValueError for the conditions of `resampled_volume_series`, before anything is uploaded
	'''
	hcache = hcache if isinstance(hcache, (OrderedDict, dict)) else OrderedDict()

	resampled = resampled_volume_series(ivolume, **kwargs)
	series, series_uid, description = resampled.series, resampled.series_uid, resampled.description

	own_tpool = tpool is None
	tpool = tpool or ThreadPoolExecutor(max_workers=threads)
	pending = []
	hcache_instances = OrderedDict()

	def _wait(limit):
		while len(pending) > limit:
			pending.pop(0).result()

	try:
		for item in resampled.slices():
			dcm_stream = BytesIO()
			item.dataset.save_as(dcm_stream)
			dcm_stream.seek(0)

			if not dry_run:
				_wait(2 * threads)
				pending.append(tpool.submit(series.pacs.upload_image, dcm_stream))

			logger.debug('series=%s resampled-series=%s/%d: slice encoded, position=%s sources=%d bytes=%d%s' % (
				series.pk, series_uid, item.number, tuple(round(v, 3) for v in item.position),
				item.sources or 0, item.encoded_size, ' (dry run)' if dry_run else ''))

			# Instance metadata, keyed by the SOP instance UID written to the file
			hmeta_idx = DicomMetaKey(IMAGING_SERVER_RESOURCE_IMAGE, DCMHEADER_SOP_INSTANCE_UID,
				str(getattr(item.dataset, DCMHEADER_SOP_INSTANCE_UID)))
			hcache_instances[hmeta_idx] = DicomMeta('%s %d' % (description, item.number), resampled.modality, meta=hmeta_idx, attrs={
				'number': item.number, 'position': item.position, 'z': item.z, 'sources': item.sources,
				'encoded_size': item.encoded_size,
			})

		_wait(0)
	finally:
		if own_tpool:
			tpool.shutdown(wait=True)

	grid, transfer_syntax = resampled.grid, resampled.transfer_syntax
	logger.info('%spatient=%s series=%s: resampled series %s "%s" (%d slices, %s voxels, %s) %s' % (
		'Dry run: ' if dry_run else '', series.model_patient.patientid, series.pk, series_uid, description, len(resampled),
		'x'.join(str(v) for v in grid.size), transfer_syntax.name if transfer_syntax else 'uncompressed',
		'processed successfully' if dry_run else 'uploaded'))

	# Add study metadata to the hcache (if not already present)
	if not hcache.get(series.parent.hmeta_key):
		hcache[series.parent.hmeta_key] = series.parent.hmeta

	# Add series metadata to the hcache
	hmeta_sx = DicomMetaKey(IMAGING_SERVER_RESOURCE_SERIES, DCMHEADER_SERIES_INSTANCE_UID, series_uid)
	hcache[hmeta_sx] = DicomMeta(description, resampled.modality, meta=hmeta_sx, attrs={
		'image': resampled.image, 'grid': grid, 'source': series.hmeta_key, 'instances': hcache_instances, 'dry_run': dry_run,
		'transfer_syntax': transfer_syntax, 'representation': resampled.representation,
	})

	return hcache


def dcm_encode_resampled_volumes(ivolume, volumes, hcache=None, **kwargs):
	'''	Create several resampled series from one imaging volume (`dcm_encode_resampled_volume` for each
		entry of `volumes`).

		@input ivolume (SonadorImagingVolume): imaging volume initialized from the source series
		@input volumes (iterable of dict): the options that identify each series: its grid (`size`,
			`spacing`, `grid` or `image`), `series_number`, `series_description` and optionally `series_uid`
			or any other option of `dcm_encode_resampled_volume`, which replaces the shared one
		@input hcache (OrderedDict, default=new): header cache the study and series metadata are added to
		@input kwargs: options shared by every series (compression, headers, `dry_run`, ...)

		@returns OrderedDict: the header cache, see `dcm_encode_resampled_volume`
		@raises ValueError when an option that identifies a single series (`size`, `spacing`, `grid`,
			`image`, `series_uid`, `series_number`, `series_description`) is given as a shared option
	'''
	hcache = hcache if isinstance(hcache, (OrderedDict, dict)) else OrderedDict()

	exclusive = [k for k in ('size', 'spacing', 'grid', 'image', 'series_uid', 'series_number', 'series_description') if k in kwargs]
	if exclusive:
		raise ValueError('Unable to encode resampled volumes: %s identify a single series and cannot be shared. '
			'Give them in the entry of each series.' % ', '.join(exclusive))

	for options in volumes:
		dcm_encode_resampled_volume(ivolume, hcache=hcache, **dict(kwargs, **dict(options)))

	return hcache


def dcm_encode_display_volume(ivolume, size=None, spacing=None, grid=None, display=None,
		series_uid=None, series_number=None, series_description=None, series_headers=None, instance_headers=None,
		source_headers=RESAMPLED_VOLUME_SOURCE_HEADERS, required_headers=None, copy_private_creators=None, sopclass_uid=None,
		derivation_description=None, reference_series=True, source_image_references=True,
		interpolator=sitk.sitkLinear, antialias=True, preserve_rescale=True, rescale_overflow=DCM_RESCALE_OVERFLOW_ADAPT,
		dcm_compression=RESAMPLED_VOLUME_COMPRESSION_DEFAULT, dcm_encoding_plugin=None, dcm_compression_options=None,
		dcm_encode_options=None, presave_callback=None, dry_run=False, hcache=None, tpool=None, threads=4, **kwargs):
	'''	Former name of `dcm_encode_resampled_volume`, with its arguments in their former order; `display` is
		the `image` option. The grid (`size`, `spacing`, `grid` or `display`), `series_number` and
		`series_description` are chosen by the caller and required.

		@input ivolume (SonadorImagingVolume): imaging volume initialized from the source series
		@input kwargs: further options of `dcm_encode_resampled_volume` (`image_type`)

		@returns OrderedDict: the header cache, see `dcm_encode_resampled_volume`
		@raises ValueError for the conditions of `resampled_volume_series`
	'''
	return dcm_encode_resampled_volume(ivolume, dry_run=dry_run, hcache=hcache, tpool=tpool, threads=threads,
		size=size, spacing=spacing, grid=grid, image=display,
		series_uid=series_uid, series_number=series_number, series_description=series_description,
		series_headers=series_headers, instance_headers=instance_headers,
		source_headers=source_headers, required_headers=required_headers, copy_private_creators=copy_private_creators,
		sopclass_uid=sopclass_uid, derivation_description=derivation_description, reference_series=reference_series,
		source_image_references=source_image_references, interpolator=interpolator, antialias=antialias,
		preserve_rescale=preserve_rescale, rescale_overflow=rescale_overflow,
		dcm_compression=dcm_compression, dcm_encoding_plugin=dcm_encoding_plugin,
		dcm_compression_options=dcm_compression_options, dcm_encode_options=dcm_encode_options,
		presave_callback=presave_callback, **kwargs)
