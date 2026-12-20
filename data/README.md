# Getting the PRECON data

1. Go to the LUMS Energy Informatics Group page: http://web.lums.edu.pk/~eig/precon.html
2. Click "Link to Download PRECON Dataset" and download the files.
3. Put the house files (House1.csv, House2.csv, ... House42.csv) in `data/precon/`.

The dataset is not included in this repository; please download it from the
source and cite the authors (see the main README).

If a file's timestamp column or whole-house column has a different name,
change `TOTAL_COL` in `analysis/config.py`; the loader finds the timestamp
column automatically.
