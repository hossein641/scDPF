from setuptools import setup, find_packages

setup(
    name="scdpf",
    version="1.0.0",
    author="Hossein Mohammadi",
    author_email="mohammadi.5@wright.edu",
    description=(
        "scDPF: Scalable rare cell detection through multi-resolution "
        "manifold learning and adaptive density peak finding"
    ),
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/hossein-mohammadi/scDPF",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.3",
        "scikit-learn>=1.0.2",
        "umap-learn>=0.5.3",
        "annoy>=1.17.0",
        "matplotlib>=3.4.0",
        "pandas>=1.3.0",
        "anndata>=0.8.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "jupyter", "loompy"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
    ],
)
