from setuptools import setup

setup(
    name='chimera_autofocus',
    version='0.0.1',
    packages=['chimera_autofocus', 'chimera_autofocus.controllers'],
    entry_points={
        'console_scripts': [
            'chimera-autofocus = chimera_autofocus.cli:main',
        ],
    },
    url='http://github.com/astroufsc/chimera-autofocus',
    license='GPL v2',
    author='William Schoenell',
    author_email='william@astro.ufsc.br',
    description='Automatic focus for chimera'
)
