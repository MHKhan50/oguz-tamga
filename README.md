# OğuzTamga

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24167553.svg)](https://doi.org/10.5281/zenodo.24167553)
[![tests](https://github.com/MHKhan50/oguz-tamga/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/oguz-tamga/actions/workflows/tests.yml)

*Evidence-stamped cross-lingual retrieval for Turkic languages*

Someone asks a question in Kazakh. The best evidence exists, but only in Turkish or Uzbek, and in a different script. Can a retriever find it, and can it say "I found nothing" when there is nothing to find?

OğuzTamga v0.1 measures exactly that for five Turkic languages: Turkish, North Azerbaijani, Kazakh, Kyrgyz and Northern Uzbek. Two of them are written in Cyrillic and three in Latin script, so 12 of the 20 directed language pairs cross scripts.

The agent never writes an answer. It returns a sentence from the target language with its source, or it abstains.

## Easy start (no terminal needed)

1. Download this repository (green **Code** button → **Download ZIP**) and unzip it, or clone it.
2. On a Mac, double-click **`start.command`** (the first time, right-click → Open, because it was downloaded).
   On Windows or Linux, run `python -m oguztamga.ui` after `pip install -e .`.
3. A page opens in your browser. Pick the task, choose your files, press **Run**. The result and every file it
   writes appear on the page, with download links.

The page runs only on your computer and needs the private link printed in the window; nothing is uploaded anywhere.
It is built from the command line, so it always offers exactly what the tool can do.

## What is tested

- **Closed set:** for each of the 20 directed language pairs, find the parallel FLORES+ sentence among about 1,000 candidates. Recall@1 and MRR.
- **Open set:** the true sentence is removed for half the queries. The agent must answer when evidence exists and abstain when it does not. The abstention threshold is set on the dev split and applied unchanged to devtest, over 5 seeds.

Methods:

| Method | Idea |
|---|---|
| `word_raw` | word TF-IDF |
| `char_raw` | character n-gram TF-IDF |
| `char_latin` | character n-grams after mapping Cyrillic and Uzbek spelling to one Latin form |
| `char_folded` | as above, diacritics removed |
| `e5_small`, `labse` | multilingual sentence embeddings (optional) |

Full protocol and hypotheses: `docs/EXPERIMENTAL_PROTOCOL.md`.

## Results (v0.1.0)

FLORES+ devtest, 1,012 sentences per language, 20 directed pairs; open-set test over 5 seeds.

**Closed set, Recall@1** (true sentence ranked first among about 1,000)

| Method | All pairs | Both Latin | Both Cyrillic | Cross-script |
|---|---|---|---|---|
| word_raw | 0.273 | 0.410 | 0.519 | 0.163 |
| char_raw | 0.398 | 0.703 | 0.831 | 0.173 |
| char_latin | 0.686 | 0.722 | 0.855 | 0.640 |
| char_folded | 0.725 | 0.768 | 0.899 | 0.674 |
| e5_small | 0.968 | 0.956 | 0.994 | 0.969 |
| labse | 0.998 | 0.998 | 0.998 | 0.998 |

![Retrieval accuracy by method and script](figures/retrieval_by_script.png)

**Open set** (true sentence removed for half the queries; threshold set on dev)

| Method | Confidence | Right move | True evidence | Wrong evidence | Answered with no evidence |
|---|---|---|---|---|---|
| word_raw | margin | 0.561 ± 0.004 | 0.188 | 0.016 | 0.065 |
| char_raw | margin | 0.608 ± 0.005 | 0.278 | 0.011 | 0.062 |
| char_folded | margin | 0.715 ± 0.006 | 0.537 | 0.012 | 0.107 |
| e5_small | top1 | 0.913 ± 0.002 | 0.889 | 0.012 | 0.063 |
| labse | margin | 0.980 ± 0.001 | 0.974 | 0.000 | 0.014 |

Each method is shown with its better confidence signal; every row is in `results/tables.md`.

![Open-set outcomes by method](figures/open_set_outcomes.png)

*Green is the right move. When the evidence exists, the character methods mostly say "nothing found" instead of
answering wrongly; when it does not exist, every method usually says so. LaBSE does both best.*

![Recall@1 for every query and evidence language](figures/recall_by_pair.png)

*Per language pair (red lines separate Latin from Cyrillic script). The character method drops to about 0.6 when the
query and the evidence are in different scripts; the dense e5_small model barely changes. Both figures:
`python scripts/plot_results.py`.*

What the numbers say:

- **Sentence embeddings win by a wide margin.** LaBSE found the right sentence 99.8% of the time in every script setting, e5-small 96.8%. The best lexical method reached 72.5%.
- **For lexical retrieval, transliteration matters a lot.** Mapping Kazakh and Kyrgyz Cyrillic to Latin and removing diacritics took cross-script Recall@1 of the character retriever from 0.173 to 0.674. For Latin pairs the Uzbek spelling mapping took it from 0.703 to 0.722, and removing diacritics to 0.768.
- **Abstention works when retrieval is strong.** With LaBSE the agent made the right move 98.0% of the time, returned a wrong sentence for 0.000 (to three decimals) of queries whose true sentence existed, and answered 1.4% of no-evidence queries.
- **Which confidence signal is better depends on the retriever.** The top-two margin beat the raw top score for all three character methods, tied for word TF-IDF and LaBSE, and was worse for e5-small (0.901 against 0.913).
- **Turkish as the target was hardest for e5-small:** Recall@1 into Turkish ranged from 0.872 to 0.942, against 0.950 or more for every other target. LaBSE showed no such gap. The cause is not tested here.

**What this does and does not show.** FLORES sentences are translations of the same English text, which makes them easy for embedding models trained on translation pairs; LaBSE is close to the ceiling here. These results say little about finding evidence in documents written separately in each language. That harder setting is the next version.

## Run it

Python 3.9 or newer. The lexical methods run on a laptop CPU in a few minutes.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -c "from huggingface_hub import login; login()"
python -m oguztamga.cli download
python -m oguztamga.cli run
```

FLORES+ is gated: first open https://huggingface.co/datasets/openlanguagedata/flores_plus while logged in and accept its conditions, then log in from the terminal with a Hugging Face read token (the `login()` line asks for it). `download` fetches only the ten files needed into `data/` and records the dataset revision. `run` writes `results/pairs.csv`, `results/summary.csv`, `results/tables.md` and `results/run_metadata.json`.

Optional sentence-embedding methods (downloads the models from Hugging Face on first use):

```bash
pip install -r requirements-dense.txt
python -m oguztamga.cli run --methods word_raw char_raw char_latin char_folded e5_small labse
```

## Using the agent

```python
from oguztamga.agent import OguzTamgaAgent

corpus = [("Қазақстан астанасы Астана.", "doc-1"), ("Алматы ең үлкен қала.", "doc-2")]
agent = OguzTamgaAgent(corpus, "kaz", method="char_folded", confidence="margin", threshold=0.05)
print(agent.answer("Kazakistan'ın başkenti Astana.", "tur"))
```

Use a threshold chosen on your own held-out data. The value above is only an example.

## Layout

```
oguztamga/   languages, normalise, data, retrievers, evaluate, agent, experiment, cli
tests/          unit and pipeline tests on a small made-up fixture (no download needed)
docs/           protocol, data card, limitations and ethics, references
results/        output of the run above
```

## About the name

**Oğuz** honours Oğuz Kağan, remembered in Turkic tradition as a common forefather of the Turks. A **tamga** is the seal or mark a Turkic tribe used as its signature; Mahmud al-Kashgari's eleventh-century *Dīwān Lughāt al-Turk* records the tamgas of the Oghuz tribes. The agent works the same way: every answer carries the mark of its source, and where there is no evidence it leaves no mark.

The name is a tribute, not a linguistic grouping. The languages here come from three branches of the Turkic family: Oghuz (Turkish, Azerbaijani), Kipchak (Kazakh, Kyrgyz) and Karluk (Uzbek).

## Limits

FLORES sentences are translations of the same English text, which makes retrieval easier than with documents written separately in each language. The transliteration is a simple hand-written mapping. See `docs/LIMITATIONS_AND_ETHICS.md`.

## Data and licence

Code: MIT. FLORES+: CC BY-SA 4.0, downloaded at run time and never stored in this repository.

## Citation

See `CITATION.cff`.


## Use it as an MCP server

MCP (Model Context Protocol) is the open standard agents and AI apps use to find and call each other's tools.
`oguztamga-mcp` (or `python -m oguztamga.mcp_server`) starts oguztamga as an MCP server over stdio, with no extra packages:
its commands become tools that MUAVİN, other agents, or any MCP client can call. Commands that serve, send, publish
or delete are not offered, so a person still takes those steps. A client configuration looks like:

```json
{"mcpServers": {"oguztamga": {"command": "oguztamga-mcp"}}}
```

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).

## Beyond v0.1: more languages, hybrid search and answers

`oguztamga.extended` sits beside the study (the v0.1 results above are unchanged):

```python
from oguztamga import extended as X
idx = X.Index.from_folder("my_notes", "tur")            # your own .txt/.md files, source = file:line
print(X.answer(idx, "Osmanlı'nın ilk başkenti", "tur")["text"])
```

- Turkmen, Tatar, Bashkir and Uyghur (Arabic script), and a rough consonant reading of Ottoman Turkish, all mapped to
  the study's common Latin spelling; transliteration back to Cyrillic for showing a query in the corpus script
- hybrid search: character n-grams plus an optional dense encoder, fused by reciprocal rank, then a reranker (word
  overlap, or a cross-encoder you supply)
- answers are quoted sentences, each with its source, labelled in the question's language; below the threshold the
  agent refuses ("Yeterli kanıt bulunamadı.")
- threshold calibration from a labelled set (risk-coverage) and a risk-coverage chart in the four project colours
- `X.serve(idx)` gives other agents a small JSON API on this computer (`POST {"query", "lang"}`)
