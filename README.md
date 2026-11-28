# dcm2niix-py

An independent Python port of [dcm2niix](https://github.com/rordenlab/dcm2niix) for converting medical research images to NIfTI and BIDS JSON sidecars. This development release targets upstream [v1.0.20241211](https://github.com/rordenlab/dcm2niix/tree/v1.0.20241211).

The converter reads selected classic and Enhanced CT and MR acquisitions, including Siemens mosaics and diffusion, Philips Achieva direct fieldmaps, and GE EPI. It also handles selected PET, Philips PAR/REC, and ECAT7 inputs. Coverage depends on the acquisition, transfer syntax, and options. Comparisons against upstream cover specific cases. See the [upstream research-use notice](NOTICE).

The converter is written in Python and the same package runs on Windows, Linux, and macOS. NumPy and the optional imagecodecs decoder have platform-specific dependencies. Lossless compression preserves every byte of the decompressed output. For irreversible JPEG 2000, differences in decoder rounding can change stored voxel values. In the tested Apple Silicon fixtures the largest observed difference from upstream was one stored intensity unit.

## Install

Use Python 3.11 or newer. From this checkout, run

~~~sh
python -m pip install .
~~~

For the optional JPEG-LS and JPEG 2000 decoders and the YAML batch command, install the extras you need with `python -m pip install ".[codecs]"`, `python -m pip install ".[batch]"`, or `python -m pip install ".[codecs,batch]"`.

## Convert a DICOM series

Create the output directory first. This example requests uncompressed NIfTI files and JSON sidecars.

~~~sh
mkdir output
dcm2niix-py -b y -z n -o output input_dicom_directory
~~~

Run `dcm2niix-py -h` for conversion options and `dcm2niix-py --port-version` for the installed package version.

## Use from Python

~~~python
from dcm2niix_py import convert

result = convert("input_dicom_directory", "output", compress=False, bids=True)
print(result.status, result.generated_files, result.errors)
~~~

The result includes per-series paths, warnings, and errors. For a memory-backed image, pass `in_memory=True` and read `result.series[0].image` after a successful conversion. Files are also written in this mode.

## Attribution

The port targets the algorithms of Chris Rorden and the dcm2niix contributors. When reporting its use, identify the port and version and cite [Li et al. (2016)](https://doi.org/10.1016/j.jneumeth.2016.03.001). See the [license](LICENSE), [attributions](NOTICE), and [component notices](docs/licensing.md).
