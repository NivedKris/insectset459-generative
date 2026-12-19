# Fidelity, identity and utility of generative augmentation for long-tailed insect sound classification

Code, results and predictions behind the paper. The first version of the study ("When Fidelity Lies") is withdrawn; nothing here uses it.

## Check the paper's numbers (no GPU, no audio)

```
pip install numpy pandas scipy statsmodels
python verify.py          # seconds
python verify.py --gee    # also refits the GEE source x tier tests; slower
```

`expected_numbers.json` lists every generated number printed in the paper, its supplement and the response letter, with its result
file. `verify.py` shares no code with `spl/` and:

1. checks the SHA-256 of the preregistration;
2. rebuilds all printed numbers from `results/` with `python -m spl.report` and compares them;
3. recomputes from `predictions/` what predictions determine: rSIPR, SIPR, judge accuracy, confidence intervals, the scarcity
   experiment, the round trip, train-on-synthetic scores, and every downstream F1 difference on validation and test.

Fidelity, discriminator, memorisation and acoustic numbers need audio or embeddings. For those, step 2 is the only check, and the
output lists them.

## Contents

| Path | What |
|---|---|
| `spl/` | data preparation, generators, classifiers, judges, metrics, statistics, report |
| `tests/` | unit tests: samplers against closed-form cases, metrics, statistics (`python -m pytest tests`) |
| `prereg/` | `PREREGISTRATION.md`, its OpenTimestamps proof (`.ots`), and `DEVIATIONS.md`: every later change, dated |
| `configs/` | decisions taken by the preregistered rules, with the evidence used |
| `results/` | run records with training histories, analysis outputs, the single test-set run |
| `predictions/` | top-1 class of every judge for every sample; recording-level predictions of every classifier |
| `data/` | species table, split indices (chunk level), filter reports |

The timestamp proof can be checked with `ots verify prereg/PREREGISTRATION.md.ots`.

## Not included

Generated samples (about 160 GB), checkpoints (about 80 GB) and raw audio are too large for this repository. Audio:
InsectSet459 (doi:10.1038/s41597-026-07123-4) and ECOSoundSet (doi:10.5281/zenodo.15043893), under their own licences.
`results/v2/FREEZE` names a commit of the development repository, whose history is not published here.

## Rerun from audio

Python 3.12 in `.venv` with `requirements.txt`; one GPU with at least 24 GB. Generator training alone is 5 GPU-hours per run, and the
whole study takes several hundred GPU-hours.

```
python -m spl.data.build --workers 32     # InsectSet459 -> data/v2
scripts/h_prepare.sh                      # optional: ECOSoundSet -> data/h_eco
scripts/run_all.sh                        # preregistered stages, applying each decision rule in order
```

Later, exploratory stages (reasons and dates in `prereg/DEVIATIONS.md`) run one at a time, in this order:
`D4 D4b D5 D6 D7 E2 E3 F2 G2Lbank G2L G2O D8 G2B`.

```
python -m spl.jobs make <stage> && scripts/queue_guard.sh jobs/<stage>.jsonl
```

MIT licence (`LICENSE`).
