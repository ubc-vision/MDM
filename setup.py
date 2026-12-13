from setuptools import find_packages, setup

setup(
    name="modular-diffusion-models",
    version="0.1.0",
    description="Box, label and mask diffusion decoders for detection, segmentation and scene graph generation.",
    packages=find_packages(include=["mdm", "mdm.*"]),
    package_data={"mdm": ["evaluation/datasets/vg/*.pytorch"]},
    python_requires=">=3.9",
    # no install_requires: install the packages listed in README.md first
)
