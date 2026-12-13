from setuptools import setup, find_packages

setup(
    name="elegantrl_dq",
    version="0.3.2",
    author="Kideng",
    author_email="luo_li_ba_suo@163.com",
    url="https://github.com/luo-li-ba-suo/Robomaster/",
    license="Apache 2.0",
    packages=find_packages(include=['elegantrl_dq', 'elegantrl_dq.*']),
    install_requires=[
        'gym>=0.19,<0.24',
        'matplotlib',
        'numpy>=1.23,<2',
        'torch>=2.7.1'],
    description="Lightweight, Efficient and Stable DRL Implementation Using PyTorch",
    classifiers=[
        # Trove classifiers
        # Full list: https://pypi.python.org/pypi?%3Aaction=list_classifiers
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: Implementation :: CPython",
        "Programming Language :: Python :: Implementation :: PyPy",
    ],
    keywords="Deep Reinforcment Learning",
    python_requires=">=3.10",
)
