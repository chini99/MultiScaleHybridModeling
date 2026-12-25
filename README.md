# Finite final length in a free boundary model of plant growth

Python code for the article

> H. Chini, A. Jebrane, A. Hakim, *Finite final length and long-time dynamics in a free boundary model of plant growth with discontinuous thresholds*, manuscript, 2026.

The code computes the length `L(t)`, the nutrient concentration `C(x,t)` and the growth factor `R(t)` in the model of Bessonov and Volpert (2006), with the scheme analysed in the article: fixed domain, graded mesh, implicit diffusion with upwind transport, and exact integration of the equation for `R` over each time step.

## Files

| File | Content |
|---|---|
| `plant_growth_scheme.py` | Solver, and Figures 1 to 4. It also prints the final lengths of Table 4. |
| `article_tables.py` | Tables 1, 2, 3 and 5. Needs `plant_growth_scheme.py` in the same folder. |

## Requirements

Python 3 with `numpy`, `scipy`, `matplotlib` and `numba`:

```
pip install numpy scipy matplotlib numba
```

Tested with Python 3.13.18, numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2 and numba 0.68.1.

## Usage

```
python plant_growth_scheme.py    # figures, several minutes
python article_tables.py         # tables, may take up to an hour (Table 1 is the longest)
```

The figures are saved in the current folder. The tables are printed in the terminal.

To recompute a single table quickly:

```
python -c "import article_tables as A; A.table_isolate()"     # Table 3, about one minute
```

## Parameters

The reference values are in the dictionary `P0` at the top of `plant_growth_scheme.py`. Any of them can be changed in a call to `run`:

```python
from plant_growth_scheme import run
out = run(2.5e5, h=2e-3)     # columns: t, L, ln R, C(L), ...
print(out[-1, 1])            # length at the end of the computation
```

## Expected values

With the reference parameters the final length is about 19.2.

## Contact

Hassan Chini
