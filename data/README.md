# Data

This directory is reserved for raw EIS, DRT, capacity, and battery aging data.
Raw data files are intentionally excluded from Git because they are large and
should be stored in an external data store, shared drive, archive, or Git LFS
only when curated as small samples.

## Local Data Layout

- `data/LCO_data/`: local LCO raw and processed experiment data. Not tracked by Git.
- `data/LFP_data/`: local LFP raw and processed experiment data. Not tracked by Git.
- `data/samples/`: small representative sample files only. These may be tracked with Git LFS.

## Provenance Checklist

Record the following information for any dataset used by the algorithms:

- Source or owner:
- Cell chemistry and cell identifier:
- Test protocol:
- Temperature condition:
- SOC/SOH range:
- EIS frequency range:
- DRT preprocessing method:
- Acquisition date or batch:
- Local storage location:

Do not commit full raw `.bin`, `.csv`, `.mat`, or spreadsheet datasets to Git.
