# Notice and third-party attribution

This repository is an independent academic study of **MeshFlow** (Qi Sun et al.,
*MeshFlow: Mesh Generation with Equivariant Flow Matching*, SIGGRAPH 2026,
[arXiv:2606.23489](https://arxiv.org/abs/2606.23489)). The model, its pretrained
weights and the benchmark results quoted from the paper belong to their authors.
We are not affiliated with them.

## What comes from where

| Content | Origin | Licence |
|---|---|---|
| `analysis/`, `tests/`, `docs/`, `figures/`, `results/tables/`, `README.md`, `diagnostics/README.md`, `Makefile`, `requirements.txt`, `CITATION.cff` | Written for this repository | MIT (see [LICENSE](LICENSE)) |
| `diagnostics/exp1_copy_diagnostics.py`, `diagnostics/exp1_export_tables.py` | Written for this project. They import modules of the upstream MeshFlow code base and must be run from inside a checkout of it. | MIT (see [LICENSE](LICENSE)) |
| `results/raw/` | Unmodified outputs and logs of those scripts on the released `bench` checkpoint. | MIT (see [LICENSE](LICENSE)) |
| Upstream MeshFlow code | **Not included.** Referenced by permalink at commit [`cd7b47d`](https://github.com/qiisun/MeshFlow/tree/cd7b47db3290e7483b0b782838bf4e13ccd440c5). | MIT, © 2026 qiisun |
| Model weights, ShapeNet data | **Not included.** Obtain them from the upstream project under their own terms. | — |

## Upstream licence text

The diagnostic scripts build on the upstream MeshFlow code base, which is
distributed under the following licence:

```text
MIT License

Copyright (c) 2026 qiisun

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
