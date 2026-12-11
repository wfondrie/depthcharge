# Installing Depthcharge

## Requirements

### uv
We recommend installing Depthcharge with [uv](https://docs.astral.sh/uv/), a fast Python package and project manager.
uv installs and manages Python for you, so you do not need to install Python or create a virtual environment yourself.
To install uv, follow the [uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/).

### PyTorch (*optional*)
Depthcharge creates PyTorch modules which you can use to create deep learning models for your application.
PyTorch can be installed automatically during Depthcharge installation; however, to get the most out of Depthcharge and PyTorch, you'll likely want to install PyTorch manually to account for any GPUs and their drivers that you may have installed.
To install PyTorch, follow the installation instructions found in the [PyTorch documentation](https://pytorch.org/get-started/locally/).

### cloudpathlib (*optional*)
Depthcharge can read data directly from cloud resources using [cloudpathlib](https://cloudpathlib.drivendata.org/stable/).
However, by default the optional requirements for each cloud provider are not included.
If you want to interact with cloud resources, install the relevant cloudpathlib optional dependencies as instructed in [cloudpathlib documentation](https://cloudpathlib.drivendata.org/stable/#installation)

## Install depthcharge

Add Depthcharge to your project with uv:
```sh
$ uv add depthcharge-ms
```

If you do not have a project yet, create one first with `uv init`.
uv will select a version of Python that Depthcharge supports and download it if needed.

### Install with pip

If you prefer to manage Python yourself, Depthcharge can also be installed with `pip`, directly from PyPI:
```sh
$ pip install depthcharge-ms
```
