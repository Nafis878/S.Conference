# QPAIN 2027 submission — *The Evaluation Protocol Invents the Signal*

Target: **2027 IEEE QPAIN**, Track 3 (Artificial Intelligence and Machine Learning).
Deadline **20 Dec 2026** via PROCONF. IEEE conference format, 4–6 pages, double-blind.

| File | What it is |
|---|---|
| `QPAIN2027_submission.pdf` | The anonymised 6-page submission PDF (all fonts embedded) |
| `latex/main.tex`, `latex/references.bib` | LaTeX source (IEEEtran, `hyperref` colour links, DOI-linked references) |
| `latex/figures/fig_mechanism.{tex,pdf}` | Fig. 1, the identity-leakage schematic (TikZ, vector) |
| `latex/figures/fig_evidence.pdf` | Fig. 2, rebuilt by `scripts/make_fig_evidence.py` from `outputs/tables/` |
| `latex/figures/fig_scaling.pdf` | Fig. 3, rebuilt by `scripts/make_fig_scaling.py` from `run_leakage_scaling.py`'s tables 60-61 |
| `paperorchestra/` | PaperOrchestra pipeline artefacts: `raw_materials/` (idea, experimental log, figures), `templates/ieee_qpain2027/` (template + guidelines), `outline.json`, `citation_map.json`, `worklog.json` |

## Build

```bash
cd paper/latex/figures && pdflatex fig_mechanism.tex      # Fig. 1
python paper/scripts/make_fig_evidence.py                 # Fig. 2
python run_leakage_scaling.py                             # tables 60-61 (~15 min)
python paper/scripts/make_fig_scaling.py                  # Fig. 3
cd paper/latex && latexmk -pdf main.tex                   # paper
```

## How it was written

The paper follows the [PaperOrchestra](https://github.com/google-research/paper-orchestra) pipeline:
outline agent → literature agent → section-writing agent → content-refinement agent.
The run in this repository had no Gemini/OpenAI keys, so each agent stage was carried out
by Claude using PaperOrchestra's own prompts and file formats. The intermediate artefacts are
in `paperorchestra/`. To rerun it with the official agents:

```bash
python paper_writing_cli.py \
  --raw_materials_dir <this repo>/paper/paperorchestra/raw_materials \
  --latex_template_dir <this repo>/paper/paperorchestra/templates/ieee_qpain2027 \
  --idea_filename idea_sparse.md --use_plotting false
```

Every number in the paper is taken from `outputs/tables/*.csv`. All 17 references were
resolved at Crossref (none retracted).

## Before submitting

* This repository is public and identifies the authors. Do not put its URL in the review
  version. Use an anonymised mirror (e.g. anonymous.4open.science) if reviewers need the code.
* Add author names and affiliations only for the camera-ready version.
