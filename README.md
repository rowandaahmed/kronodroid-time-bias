# Leakage, time bias and continual learning on KronoDroid

Code for the paper "When the Calendar Predicts the Label: Leakage, Time Bias and Continual Learning in Hybrid Android Malware Detection".

## Data

Download the real-device subset of KronoDroid from https://github.com/aleguma/kronodroid
(`real_device/real_legitimate_v1.zip` and `real_device/real_malware_v1.zip`) and unzip both CSV files into one folder.
Please cite the dataset paper (Guerra-Manzanares et al., Computers & Security 110, 2021).

## Steps

```bash
pip install -r requirements.txt
python prep.py <csv folder> clean.parquet          # removes leaking columns, bad dates, duplicates
python bias.py clean.parquet 5 bias.csv            # Table 2: date-only and month-matched controls, 5 seeds
python runner.py clean.parquet grid/               # Table 4: time-aware benchmark, 5 seeds (about 1.5 h on 4 CPU cores)
python figs.py grid/ figs/                         # Figures and the summary table
python figs_extra.py clean.parquet bias.csv figs/table_stream.csv figs/   # year distribution, protocol comparison
```

Optional:

- `contrast.py`: segment-structured contrastive encoder with active learning (negative result in the paper).
- `bert_stream.py`: hybrid-token BERT under the same protocol (needs a GPU; `--tiny` runs a CPU smoke test).

## Emulator subset

```bash
python prep.py <emulator csv folder> emu.parquet emu   # also drops FilesInsideAPK (0 for every malware sample there)
python bias.py emu.parquet 5 emu_bias.csv
python runner.py emu.parquet emu_grid/ replication
python stats.py emu_grid/                              # paired Wilcoxon tests over quarters
```

## Columns removed from the model input

`Detection_Ratio`, `Scanners`, `TimesSubmitted` (VirusTotal), `MalFamily` (label information), `Package`, `sha256` (identifiers),
`NrContactedIps` (constant). `HighestModDate` is used only to order and split the data.

## License

MIT
