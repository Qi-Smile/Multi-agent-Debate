from setuptools import setup, find_packages

setup(
    name="mad-gcg-attack",
    version="1.0.0",
    description="GCG Attack on Multi-Agent Debate Systems",
    author="Senmao Qi",
    author_email="senmao_qi@mail.sdu.edu.cn",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "tqdm>=4.65.0",
        "openai>=1.0.0",
    ],
    extras_require={
        "vllm": ["vllm>=0.2.0"],
        "dev": [
            "pytest>=7.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "mad-attack=attack.gcg_optimizer:main",
        ],
    },
)
