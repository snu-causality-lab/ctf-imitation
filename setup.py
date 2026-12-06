"""Install: pip install -e ."""
from setuptools import setup

setup(
    name="ccil-experiments",
    version="0.1.0",
    description=(
        "Counterfactual Causal Imitation Learning experiments: "
        "edge-level ctf-Rand, soft-policy simulation, CI-based diagnosis, "
        "and partial-ID via the canonical-domain LP."
    ),
    python_requires=">=3.9",
    package_dir={"": "src"},
    py_modules=[
        "ctf_intervention",
        "diagnostic",
        "exact_regime_pipeline",
        "model",
        "model_utils",
        "parsers",
        "partial_id_nde",
        "regime_recovery",
        "soft_policy",
        "stat_utils",
        "utils",
    ],
    install_requires=[
        "numpy>=1.23,<2.5",
        "scipy>=1.10",
        "networkx>=2.8",
        "matplotlib>=3.7",
        "lark-parser>=0.12",
        "joblib>=1.3",
        "tqdm>=4.66",
    ],
)
