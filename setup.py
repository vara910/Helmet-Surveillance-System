from setuptools import setup, find_packages

setup(
    name='helmet-surveillance-system',
    version='0.1.0',
    author='Your Name',
    author_email='your.email@example.com',
    description='A machine learning surveillance system for detecting helmet violations using OpenCV.',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'opencv-python',
        'numpy',
        'scikit-learn',
        'tensorflow',  # or 'torch' if using PyTorch
        'pandas',
        'matplotlib',
        'PyYAML',
        'imutils',
        'tqdm',
    ],
    entry_points={
        'console_scripts': [
            'helmet-surveillance=app:main',  # Adjust according to your main function
        ],
    },
)