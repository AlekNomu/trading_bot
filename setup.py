"""Setup script for the trading_bot package."""
from setuptools import setup, find_packages

setup(
    name="trading_bot",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        line.strip()
        for line in open("requirements.txt").readlines()
        if line.strip() and not line.startswith("#")
    ],
    python_requires=">=3.8",
    author="Alek",
    description="Advanced crypto trading bot with multiple strategies",
)
