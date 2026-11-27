# Durham-Jazan at AISA-ArabicFC 2026

This is the code for our entry to the AISA-ArabicFC shared task on Arabic function calling, held at ArabicNLP 2026. Each request comes in Arabic with about four candidate tools. The system has to pick the right tool and fill in its arguments, or answer `none` when no tool fits.

**Paper:** *Durham-Jazan at AISA-ArabicFC: A Field-Wise QLoRA Ensemble and the Sensitivity of
Exact-Match Scoring.* Amal Saad Alshehri, Nelly Bencomo, Housam Babiker, and Amir Atapour-Abarghouei.
In *Proceedings of The Fourth Arabic Natural Language Processing Conference: Shared Tasks*,
pages 1552 to 1563, Budapest, Hungary, 2026.
https://aclanthology.org/2026.arabicnlp-sharedtasks.200/

## The system

We trained six QLoRA adapters on two open 7B models, ALLaM-7B-Instruct and Qwen2.5-7B-Instruct, and took a majority vote separately on each argument. Everything ran on one 16 GB consumer GPU. The entry finished 9th of 17 in Track A, 8th of 17 in Track B, and 11th of 21 in the Track C dialect diagnostic.

## What we found in the data

In every training and development row that calls a tool, the correct tool is the first of the four candidates. A system that always picks the first candidate therefore scores the same tool accuracy (FnAcc) as our six models.

When we shuffled the candidates, the voted system lost 0.202 FnAcc and 0.190 ArgEM on development. Some members depended on position far more than others, from -0.064 for the strongest member to -0.650 for one ALLaM member. Retraining one adapter per base model with the candidates in random order removed the problem: shuffled-order FnAcc rose from 0.839 to 0.985 for ALLaM and from 0.936 to 0.996 for Qwen, with almost no cost on the original order.

- `scripts/audit_candidate_order.py` checks where the correct tool sits in any release of the data.
- `predictions/shuffled/` and `scripts/score_shuffle_vote.py` reproduce the shuffle test without a GPU.
- `scripts/permute_candidates.py` builds the shuffled training file (seed 20260816), and `scripts/score_permtrain.py` scores the retrained adapters in `predictions/permtrain/`.

## Scoring

The organisers updated the reference data six times and the scorer four times during the task. Our submitted paper used the scorer of 23 June with release v1.4. The blind test and the camera-ready paper use the final scorer of 24 July with release v1.6. Both scorers are kept in `scorer/`, and these two commands regenerate the development numbers under each:

    python scripts/rescore_final_evaluator.py --scorer scorer/final_20260724 --gold 35338790
    python scripts/rescore_final_evaluator.py --scorer scorer/submitted_20260623 --gold f43e65a2

The headline ArgEM moves only from 0.822 to 0.824 between the two.

## Layout

    scripts/             training, inference, voting and analysis
    src/aisa/            prompts, normalisation, canonicalisation
    predictions/         the four files submitted for the blind test
    predictions/members/ each member's blind predictions
    predictions/dev/     the same on the development split
    scorer/              the official scorer, pinned at 23 June and 24 July 2026
    docs/                our data use disclosure

The voting code and both rules are in `scripts/ensemble_vote.py`.

## Running it

A full run needs the task data and the six adapters, and neither is in this repository. These are the steps we ran:

    python3 scripts/prepare_data.py
    python3 scripts/augment_negatives.py --input train.jsonl \
            --output train_st_aug.jsonl --source sharedtask
    python3 scripts/prepare_blind.py
    bash scripts/run_blind.sh data/processed_blind/test.jsonl out.jsonl

The members were trained on `train_st_aug.jsonl` with `scripts/train_qlora.py`. On the development split, `run_blind.sh` reproduces ArgEM 0.822. Decoding is greedy, so runs repeat in the same environment.

## The two rules

After decoding we apply two simple rules, both counted from the training split only.

- **Year rule.** When a hotel or appointment request gives no year, the year is set to 2023, as it is in most training rows (666 of 816 hotel dates and all 48 appointment dates).
- **Omit rule.** `recipient_iban` and `insurance_number` are dropped unless the value appears in the request. In the training data, whenever these fields are kept, the value is in the request.

Either rule can be switched off with `--no-year-rule` or `--no-omit-rule`. The four files in `predictions/` are the four combinations, and V1, with both rules, was our pre-registered primary.

## Checking our results

You can check the vote and both rules on a CPU in seconds, using the member predictions in `predictions/members/` and a checkout of the organisers' evaluator:

    python3 scripts/ensemble_vote.py \
        --preds predictions/members/blind_{v10,v12,v7b,v7,aC,qC}.jsonl \
        --names v10 v12 v7b v7 aC qC \
        --train-conventions --input <blind test.jsonl> --out check.jsonl

The output should match `predictions/V1_year_and_omit.jsonl` row for row. Without `--train-conventions` it should match `V3_no_rules.jsonl`.

## Not included

- The task data and the official evaluator, which belong to the organisers.
- The six adapters (about 1.9 GB in total). We are happy to share them on request.
- The training recipes for the four older members (`v10`, `v12`, `v7b`, `v7`).

The scripts were written on one machine and some still expect local paths, such as the organisers' evaluator under `baselines/`.

## Data use

The adapters were trained on the provided training split, negatives derived from it, and 68 hand-written no-tool utterances. The development split was used to choose members and report scores, and the blind test was read as input only. Details are in `docs/RESOURCE_DISCLOSURE.md`.

## Citation

```bibtex
@inproceedings{alshehri-etal-2026-durham-jazan,
    title = "{D}urham-Jazan at {AISA}-{A}rabic{FC}: A Field-Wise {QL}o{RA} Ensemble and the Sensitivity of Exact-Match Scoring",
    author = "Alshehri, Amal Saad  and
      Bencomo, Nelly  and
      Babiker, Housam  and
      Atapour-Abarghouei, Amir",
    booktitle = "Proceedings of The Fourth {A}rabic Natural Language Processing Conference: Shared Tasks",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.arabicnlp-sharedtasks.200/",
    doi = "10.18653/2026.arabicnlp-sharedtasks.200",
    pages = "1552--1563"
}
```
