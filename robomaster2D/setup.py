from setuptools import setup, find_namespace_packages

setup(name='RMUA_simulator_gym',
      version='2.0.2',
      packages=find_namespace_packages(include=['robomaster2D', 'robomaster2D.envs', 'robomaster2D.envs.src*']),
      package_dir={'': '.'},
      install_requires=['gym>=0.19,<0.24', 'numpy>=1.23,<2'],
      extras_require={'render': ['pygame>=2.6,<3', 'opencv-python-headless>=4.11,<4.12']},
      package_data={'robomaster2D': ['envs/*.ttf', 'envs/*.pgm', 'envs/imgs/*.png', 'envs/imgs/buttons/*.png',
                                      'path_planning/cmake-build-debug/*.so']}
)
