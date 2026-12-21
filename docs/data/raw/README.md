# data/raw

Input of `empirical/clean.py`, not in the repository: OptionsDX end-of-day option chains for SPX and VIX,
2020, one 7z archive per underlying (file names set in `empirical/clean.py`), one text file per month,
quotes at 16:00, with bid and ask per strike for calls and puts and the underlying level (SPX index, VIX spot).
`empirical/clean.py` unpacks them into `data/raw/extracted/`.
