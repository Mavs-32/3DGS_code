from setuptools import setup, find_packages

setup(
    name="foci",
    version="0.1.0",
    description="A Python package for foci project",
    author="Mario Gomez Andreu and Maximum Wilder-Smith",
    author_email="margomez@ethz.ch",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "matplotlib",
        "viser>=1.1",
        "plyfile",
        "scipy",
        "astar==0.99",
        "casadi>=3.8",
        "warp-lang>=1.19",
    ],
    extras_require={"legacy-viewer": ["open3d"]},
    python_requires=">=3.11",
    include_package_data=True,
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
