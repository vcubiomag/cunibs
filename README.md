# cuNIBS

[![image](https://img.shields.io/pypi/v/cunibs.svg)](https://pypi.python.org/pypi/cunibs)
[![image](https://img.shields.io/pypi/l/cunibs.svg)](https://github.com/vcubiomag/cunibs/blob/main/LICENSE)
[![image](https://img.shields.io/pypi/pyversions/cunibs.svg)](https://pypi.python.org/pypi/cunibs)

[**Documentation**](https://vcubiomag.github.io/cunibs/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://vcubiomag.github.io/cunibs/hero-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://vcubiomag.github.io/cunibs/hero-light.png">
  <img alt="cuNIBS. (a) Gray-matter electric field of a MagVenture C-B70 coil at C3. (b) Wall time per task for cuNIBS and SimNIBS 4.6. (c) ROI-mean field from cuNIBS against SimNIBS 4.6 for 400 head-target pairs." src="https://vcubiomag.github.io/cunibs/hero-light.png">
</picture>

cuNIBS computes the electric field that transcranial magnetic stimulation (TMS)
induces in an individual head model. It solves the full-volume finite-element
model on an NVIDIA GPU and reads head models built with the SimNIBS
[CHARM](https://simnibs.github.io/simnibs/build/html/documentation/command_line/charm.html)
pipeline.

Many TMS analyses solve the same head model hundreds or thousands of times.
cuNIBS builds the solver for a head once, keeps it on the GPU, and reuses it for
every solve, so each additional placement takes milliseconds.

## Installation

```bash
python -m pip install "cunibs[cu13]"
```

Choose one extra: `cu13` or `cu12` install the CUDA libraries from pip, and
`cu13-local` or `cu12-local` use a CUDA toolkit already on the machine. cuNIBS
needs an NVIDIA GPU, a driver that supports CUDA 13 (r580 or later) or CUDA 12
(r525 or later), and CPython 3.12 to 3.14 on x86-64 Linux or Windows. See
[Installation](https://vcubiomag.github.io/cunibs/start/installation/).

## Quick start

This example uses the Ernie head model from the
[SimNIBS example dataset](https://simnibs.github.io/simnibs/build/html/dataset.html).
Run it from the directory that contains `m2m_ernie`.

```python
from pathlib import Path

from cunibs import Coil, Placement, Subject

model_dir = Path("m2m_ernie")
coil = Coil.load("MagStim_D70")
placement = Placement("C3", handle_deg=45)

with Subject.from_mesh(model_dir / "ernie.msh") as subject:
    result = subject.simulate(coil, placement, didt=1.0e6)

print(f"Peak gray matter field: {result.peak_magnE():.3f} V/m")
print(f"Peak location (mm): {result.peak_location_mm()}")
print(f"Focality at 50%: {result.focality(0.5) * 1e6:.3f} cm³")
result.save("ernie_c3.h5")
```

```
Peak gray matter field: 1.699 V/m
Peak location (mm): [-49.31173924  16.29468398  57.16744124]
Focality at 50%: 15.416 cm³
```

[First simulation](https://vcubiomag.github.io/cunibs/start/first-simulation/)
explains each step.

## What you can do

- [Compare coil placements](https://vcubiomag.github.io/cunibs/guides/compare-placements/)
  on one head, reusing the solver for every placement.
- [Process a cohort](https://vcubiomag.github.io/cunibs/guides/process-a-cohort/)
  with the same placement rule on each subject.
- [Measure a region or a depth profile](https://vcubiomag.github.io/cunibs/guides/region-and-depth/)
  near a cortical target.
- [Estimate the effect of conductivity uncertainty](https://vcubiomag.github.io/cunibs/guides/conductivity-uncertainty/)
  by solving the full model for every conductivity draw.
- [Optimize the coil placement](https://vcubiomag.github.io/cunibs/guides/optimize-placement/)
  for a cortical target without a forward solve per candidate.

Reported field values use harmonic recovery by default, which keeps separate
values on each side of a tissue boundary. Read
[Field recovery](https://vcubiomag.github.io/cunibs/concepts/field-recovery/)
before reporting peak values, and
[Coming from SimNIBS](https://vcubiomag.github.io/cunibs/start/from-simnibs/) if
you know SimNIBS.

## Citation

If you use cuNIBS in published work, cite the cuNIBS paper. If you report fields
from harmonic recovery, or compare recovery modes, cite the recovery paper too.
BibTeX entries are on the
[Citation](https://vcubiomag.github.io/cunibs/project/citation/) page.

- Achanta S, Makaroff SN, Hadimani RL. [cuNIBS: fast, feasible and reproducible
  TMS electric-field modeling for personalized coil
  placement](https://arxiv.org/abs/2612.14994). arXiv:2612.14994, 2026.
- Achanta S, Makaroff SN, Hadimani RL. [Gradient recovery at tissue interfaces: a
  source of variation in transcranial magnetic stimulation electric-field
  modeling](https://arxiv.org/abs/2612.15009). arXiv:2612.15009, 2026.

## License

cuNIBS is released under the GNU General Public License v3.0.
