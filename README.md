# CausticBeams

Numerical code accompanying the paper:

Shuxi Liu, Chenglin Xing, Tianya Shao, Dongyang Xie, and Daomu Zhao,
*Engineering geometrical optical singularities: the inverse design of 3D asymmetric caustic surfaces*,
Optica **13**, 1324–1333 (2026). [DOI: 10.1364/OPTICA.603090](https://doi.org/10.1364/OPTICA.603090).

| File | Purpose |
| --- | --- |
| `3DCausticOptimizer.py` | Designs 3D caustic surfaces using homotopy continuation and numerical optimization, reconstructs input phases, and simulates propagation. |
| `RotationalCaustics.py` | Designs and simulates rotationally symmetric caustics and analyzes their orbital angular momentum spectrum. |
| `TransverseCaustics.py` | Calculates and simulates transverse caustic lines, including circular and astroid examples. |
| `CylindricalCaustics.py` | Calculates and simulates propagation-invariant cylindrical caustics. |
| `ExperimentalEncoding.py` | Encodes complex optical fields on a phase-only spatial light modulator. |
| `ExperimentalImageProcessingFig2.py` | Analyzes experimental images and extracts beam radii for Fig. 2. |
| `ExperimentalImageProcessingFig4.py` | Aligns experimental images and overlays theoretical caustic curves for Fig. 4. |

The `images_inverse` and `cubic` folders are placeholders for the experimental images used by the corresponding image-processing scripts.
