# Sonador 3D: Imaging
This library is part of [Sonador 3D](https://code.oak-tree.tech/oak-tree/medical-imaging/sonador3d) and provides base classes and the core interfaces needed for working with "imaging volumes" (3D representations of pixel data) and interfacing with [SimpleITK](https://simpleitk.org/).

Please refer to the [Sonador 3D repository](https://code.oak-tree.tech/oak-tree/medical-imaging/sonador3d) for additional information and installation instructions.


## Resampled volumes
A scan is often larger than a viewer or a planning tool needs: a CT of more than a thousand slices takes a long time to download and to render in 3D. `sonador3d_imaging` can write a copy of an imaging volume resampled to another grid as a new series of the same study, so that a tool can load the coarser copy first and fetch the acquisition only when it needs it.

The copy is a derived DICOM series: it keeps the patient, study and frame of reference of its source, records how it was made and references the source series and instances, so that a reader can always tell it from the acquisition and find the original.

The application decides which copies exist. It chooses the grid of each copy (a voxel count, a voxel size, or a grid of its own), its series number and its series description; the library has no default for any of them.

```python
from sonador3d_imaging.volume import SonadorImagingVolume
from sonador3d_imaging.tasks import dcm_encode_resampled_volume, dcm_encode_resampled_volumes

ivolume = SonadorImagingVolume(sx)                   # sx: the source ImagingSeries

# One series: a grid of 256 voxels per axis covering the extent of the source
hcache = dcm_encode_resampled_volume(ivolume, size=256, series_number=901, series_description='Half resolution')

# Several series in one call: an isotropic 2 mm grid and a 128 voxel grid
hcache = dcm_encode_resampled_volumes(ivolume, [
	dict(spacing=2.0, series_number=902, series_description='2 mm isotropic'),
	dict(size=128, series_number=903, series_description='Quarter resolution'),
])
```

The task uploads the series to the imaging server of the source and returns a header cache (`hcache`) describing the study and the series created; `dry_run=True` encodes without uploading. The pieces are available on their own in `sonador3d_imaging.helpers`: `image_resample_grid` computes a grid, `resample_image` returns the resampled `SimpleITK.Image`, and `resampled_volume_series` prepares the DICOM datasets of a series without uploading them (`ResampledVolumeSeries.slices`).

What the copy records:

* **Geometry.** A size-based grid covers exactly the extent of the source with anisotropic voxels; a spacing-based grid covers the extent rounded up to whole voxels. Each slice carries its `ImagePositionPatient`, `ImageOrientationPatient`, `PixelSpacing` and `SliceThickness`.
* **Provenance.** `ImageType` is `DERIVED\SECONDARY`, the third value of the source (`AXIAL` for a CT) and `RESAMPLED`; `DerivationDescription` states both grids and the interpolation; `ReferencedSeriesSequence` and `SourceImageSequence` name the source. Pass `image_type` to state another Image Type.
* **Intensities.** The copy keeps the units of the source (HU for a CT). The samples are filtered and interpolated, so individual values differ from the acquisition. The stored representation always covers the intensity range of the copy and is never saturated: the rescale of the source is kept and widened when possible, replaced otherwise (`rescale_overflow="raise"` refuses instead).
* **Headers.** Patient, study, clinical trial and acquisition headers are copied from the source; `series_headers` and `instance_headers` add or replace attributes, and `copy_private_creators` copies the private blocks of the named private creators.

The stored pixel representation and the compression are those of the Sonador IO client (`sonador.imaging.helpers.pixeldata`).

### Compression
`dcm_compression` selects the transfer syntax of the pixel data: a pydicom UID or one of the aliases below (`dcm_compression_transfer_syntax`). RLE Lossless is the default. The encoder installed for the syntax is used (`dcm_compression_backends`: pydicom encoding plugins first, then [imagecodecs](https://pypi.org/project/imagecodecs/)); `dcm_encoding_plugin` forces one (`"gdcm"`, `"pydicom"`, `"pyjpegls"`, `"pylibjpeg"` or `"imagecodecs"`). `dcm_supported_compressions()` lists the encoders installed for each syntax; it does not know the stored representation, whose restrictions are listed in the table (the imagecodecs JPEG-LS and lossless JPEG encoders take unsigned samples only, so they reject the signed output of `preserve_rescale=False` or of a source without a rescale). Lossy codecs take their parameters from `dcm_compression_options` (`jls_error`, `j2k_psnr` or `j2k_cr`, `jpeg_quality`; numbers or, for the JPEG 2000 quality layers, lists) and record `LossyImageCompression` `01` with the method and per-slice ratio; a source that was lossy compressed before stays `01` and keeps its history. The sample precision of every codestream equals `BitsStored`.

| `dcm_compression` | Transfer syntax | Lossless | Encoder | Stored values | Cornerstone3D | SimpleITK (GDCM) |
|---|---|---|---|---|---|---|
| `None`, `"none"` | Explicit VR Little Endian | yes | native | any | yes | yes |
| `"deflate"`, `"zlib"` | Deflated Explicit VR Little Endian (whole dataset) | yes | native | any | yes | yes |
| `"rle"` (default) | RLE Lossless | yes | pydicom, gdcm, pylibjpeg-rle | any | yes | yes |
| `"jpeg-lossless"`, `"huffman"` | JPEG Lossless SV1 (process 14, predictor 1; Huffman coded) | yes | imagecodecs | unsigned | yes | yes |
| `"jpeg-ls"` | JPEG-LS Lossless | yes | pyjpegls (signed or unsigned), imagecodecs (unsigned) | see encoder | yes | yes |
| `"jpeg-ls-near"` | JPEG-LS Near-Lossless (`jls_error`, default 2) | bounded error | pyjpegls (signed or unsigned), imagecodecs (unsigned) | see encoder | yes | yes |
| `"jpeg2000"`, `"j2k"` | JPEG 2000 Lossless (reversible wavelet) | yes | pylibjpeg-openjpeg, imagecodecs | any | yes | yes |
| `"jpeg2000-lossy"` | JPEG 2000 (`j2k_psnr`, default 60 dB; `j2k_cr` with pylibjpeg) | no | pylibjpeg-openjpeg, imagecodecs | any | yes | yes |
| `"htj2k"` | High-Throughput JPEG 2000 Lossless (`1.2.840.10008.1.2.4.201`) | yes | imagecodecs (OpenJPH) | any | yes | yes (GDCM with OpenJPEG >= 2.5) |
| `"jpeg"`, `"dct"` | JPEG Extended 12 bit (`jpeg_quality`, default 90) | no | imagecodecs | unsigned, at most 12 bits; stored as 12 | yes | yes |
| `"jpeg-baseline"` | JPEG Baseline 8 bit (`jpeg_quality`) | no | imagecodecs | unsigned, at most 8 bits; stored as 8 bit samples (`BitsAllocated` 8), which CT Image Storage does not allow: pass a `sopclass_uid` that does (e.g. Secondary Capture Image Storage, whose required `ConversionType` is written as `WSD` unless the source or `series_headers` provide one) | yes | yes |

Not offered by these helpers: LZW, LZ4 and standalone Huffman/entropy coders, which have no DICOM transfer syntax (Huffman coding is the entropy stage of lossless JPEG, LZ77/Huffman that of deflate); compression across slices: every slice is encoded as its own single-frame instance, so the JPEG 2000 Part 2 multi-component transfer syntaxes (PS3.5 A.4.4, `1.2.840.10008.1.2.4.92` / `.93`, which can apply a wavelet transform across the frames of a multi-frame object) are not used; and the lossy HTJ2K syntaxes, whose encoder parameters (OpenJPH quantization steps) do not map onto the PSNR / ratio options used here.
