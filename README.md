# Depression questionnaire gaps (pilot)

This pilot tests whether a language model can find experiences that people describe in a depression forum but that common questionnaires do not capture, which could point to symptoms that are not yet widely recognized. It compares these experiences with the PHQ-9 (Kroenke et al., 2001), a widely used 9-item depression screener based on DSM criteria, and then with the HiTOP-SR (Simms et al., 2022), 405 items across 76 scales covering many kinds of psychopathology, to check whether a broader questionnaire already covers what the PHQ-9 misses.

## Data

The posts are from r/depression on Reddit in 2018, from the dataset of Low et al. (2020). 400 posts of 300 to 4,000 characters were drawn at random. Usernames are not used.

1. `deepseek-flash` (thinking enabled) extracted each experience a post describes as a short neutral label and a verbatim quote. This produced 3,156 experiences from 395 posts. 
2. `deepseek-flash` tagged what each experience is attributed to in the post. Experiences attributed to medication, physical illness or coping strategies were excluded, leaving 2,812.
3. Condition names, diagnosis terms, subreddit names and medication names were then replaced with `[condition]` or `[medication]` before embedding and the coverage pipeline.

Examples presented below are presented in form of the neutral labels from step 1 rather than direct quotes.

## Method

```mermaid
flowchart LR
    A["400 posts"] --> B["3,156 experiences"]
    B --> C["2,812 after<br/>stated-cause filter"]
    C --> D["1,986 symptoms"]
    D --> E["PHQ-9<br/>all 9 items"]
    D --> F["HiTOP-SR<br/>nearest items of 405"]
    E --> G["217 covered<br/>by neither"]
    F --> G
    G --> H["Themes"]
```

All four steps use Claude Sonnet 5.5 at low effort, with tools disabled, in batches of 20 to 40 experiences.

1. **Symptom filter.** Experiences that describe identity, uncertainty about a diagnosis, attitudes to treatment, interests or life circumstances, rather than a symptom, are excluded. 1,986 remain.
2. **PHQ-9 coverage.** The model sees all 9 items and decides, for each experience, whether a person with this experience would score higher on an item because of it. The answer is `full` (an item captures the core of the experience), `part` (an item captures part of it) or `none`. 
3. **HiTOP-SR coverage.** The same prompt and answers. For each experience, `all-mpnet-base-v2` (Reimers & Gurevych, 2019) retrieves the 30 most similar of the 405 items. Experiences are judged in batches of 20 against the combined list for the batch (about 190 items per call, range 60–250). 
4. **Themes.** The model proposes themes for the experiences that neither questionnaire covers, then assigns each experience to one theme or to "other". 

## Results

Share of experiences covered:

| | Full | Part | None |
|---|---|---|---|
| PHQ-9 | 695 (35%) | 832 (42%) | 459 (23%) |
| HiTOP-SR | 708 (36%) | 914 (46%) | 364 (18%) |

Examples of experiences with a full match:

| Experience | PHQ-9 | HiTOP-SR |
|---|---|---|
| Can hardly get through day without crying | full: feeling down, depressed, or hopeless | full: I felt depressed |
| Sees little point carrying on | full: feeling down, depressed, or hopeless; thoughts that you would be better off dead | full: I felt hopeless about the future |
| Too awkward and anxious to meet people | none | full: I was uncomfortable meeting new people |
| Drinking more alcohol | none | none |

Number of items used in full matches:

| | Items | Items used in full matches |
|---|---|---|
| PHQ-9 | 9 | 9 |
| HiTOP-SR | 405 | 121 |

Top scales among the 242 experiences matched by the HiTOP-SR but not the PHQ-9 (by first matched item):

| Scale | N | Example experience | HiTOP-SR item |
|---|---|---|---|
| Distress-Dysphoria | 60 | Feels stressed and nerve-wracked | I felt nervous and on edge |
| Social Anxiety | 28 | Overly shy around strangers | I felt shy around other people |
| Emotionality | 27 | Feels angry and irritable constantly | I was very irritable |
| Dissociation | 20 | Does not feel like real person | I felt like I no longer existed |
| Social Aloofness | 19 | Wants to be left alone | I did not feel like spending time with people |
| Mistrust | 11 | Cannot trust anyone | Others could not be trusted |

Experiences with no full or partial match in either questionnaire (To compare with the questionnaires, see the full item lists: [PHQ-9](data/items/phq9.csv) and [HiTOP-SR](data/items/hitop_sr.csv)):

| Theme | N | Example experiences |
|---|---|---|
| Loneliness and having no friends | 25 | Feels totally alone; unable to make friends |
| No one to confide in or who cares | 18 | No one to talk to who cares; no one knows how bad it is |
| Feeling unwanted, left out or not belonging | 17 | Felt left out and like black sheep; feels left behind |
| Condition worsening, returning or fear of relapse | 17 | Condition began to spiral; scared of relapse |
| Fear of abandonment or losing relationships | 16 | Expects being abandoned; fearing losing mutual friends |
| Consuming or obsessive thoughts | 14 | Thoughts are all-consuming; overthinks friendships to obsession |
| Alcohol, drug and tobacco use | 12 | Failed to control drinking; using multiple substances weekly |
| Longing and rumination over lost relationships | 12 | Daily thoughts about ended relationship; wants lost friendships back |
| Feeling lost and unable to cope | 11 | Does not know how to cope; needs help |
| Anger, resentment and aggression | 8 | Frustrated with society; bitterness |
| Confusing or overwhelming emotions | 8 | Does not know how they feel; felt many feelings at once |
| Monotony and distorted sense of time | 8 | Hates daily sameness; time feels stretched |
| Fear of disclosure and others' reactions | 7 | Terrified to admit problem; fears sister finding out |
| School and work difficulties | 7 | Worries about being fired; dreads despised classes |
| Withdrawing from or pushing people away | 6 | Feels he is pushing girlfriend away; seclusion feels like a huge wall |
| Worry about death or pain of loved ones | 6 | Fears what will happen after mother dies; fears friend may die overnight |
| Other | 25 | Upset and crying are fleeting; never has things to say |

Some themes, such as worsening of the condition, needing help and fear of disclosure, are about the course of the illness or help-seeking rather than current symptoms, which neither questionnaire covers. Substance use is also uncovered because HiTOP-SR v1.0 does not include a general substance-use scale (only four items on sex-related substance use).

### Stability

The full pipeline was run a second time with the same model (Sonnet, low effort) to check how stable the judgements are.

| | Symptom filter | PHQ-9 | HiTOP-SR |
|---|---|---|---|
| Agreement, covered or not (Cohen's κ) | 97% (0.93) | 93% (0.81) | 92% (0.73) |
| full/part/none: quadratic-weighted κ (Cohen, 1968) | | 0.88 | 0.82 |

Disagreements between the two runs go both ways in similar numbers. The second run kept 2,004 experiences as symptoms (first run: 1,986) and found 223 covered by neither (first run: 217). Its themes were broadly similar, led again by loneliness, having no one to confide in and fear of abandonment.

## Next steps 

Have two raters judge a random sample of all three answers (full, part, none) to measure how often the model agrees with people; repeat the judgements with other models; run the analysis on posts from a forum about another condition, to check which uncovered experiences are specific to depression.

## Reproducing the results

The extracted experiences and run outputs are not included in this repository, because they contain verbatim quotes from posts. The pipeline calls the Claude Code CLI (`claude -p`) with a Claude subscription.

```
pip install -r requirements.txt sentence-transformers
./reproduce.sh
```

`reproduce.sh` runs every step in order and prints all the numbers in this README. An interrupted run continues from the last completed batch. `--model` and `--effort` select another Claude model. With 4 parallel calls, steps 1 and 2 take about 2.5 minutes. A full run with Sonnet uses about 220 calls and 0.9 million tokens.

- `reproduce.sh`: all steps in order
- `pipeline/run_pipeline.py`: the four steps
- `pipeline/mask.py`: masking of condition, subreddit and medication terms
- `pipeline/make_top30.py`: the 30 nearest HiTOP-SR items for each experience (`all-mpnet-base-v2`)
- `pipeline/summarize_run.py`: all coverage, item and theme numbers for a run
- `pipeline/compare_runs.py`: agreement between two runs (percent, Cohen's κ, weighted κ)
- `pipeline/make_rating_sheet.py`, `pipeline/summarize_rating.py`: hand check of partial matches (a one-key-per-answer page, then counts with confidence intervals)
- `tests/`: tests of answer parsing and result saving (`pytest`)
- `data/items/`: PHQ-9 and HiTOP-SR items (HiTOP-SR version 1.0, from the `hitop` R package; Girard, 2026)

## References

Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37–46.

Cohen, J. (1968). Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit. *Psychological Bulletin*, 70(4), 213–220.

Girard, J. (2026). *hitop: Score and distribute HiTOP Society questionnaire instruments* (R package version 0.2.0). https://github.com/jmgirard/hitop

Kroenke, K., Spitzer, R. L., & Williams, J. B. W. (2001). The PHQ-9: Validity of a brief depression severity measure. *Journal of General Internal Medicine*, 16(9), 606–613.

Low, D. M., Rumker, L., Talkar, T., Torous, J., Cecchi, G., & Ghosh, S. S. (2020). Natural language processing reveals vulnerable mental health support groups and heightened health anxiety on Reddit during COVID-19: Observational study. *Journal of Medical Internet Research*, 22(10), e22635.

Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)* (pp. 3982–3992).

Simms, L. J., Wright, A. G. C., Cicero, D., Kotov, R., Mullins-Sweatt, S. N., Sellbom, M., Watson, D., Widiger, T. A., & Zimmermann, J. (2022). Development of measures for the Hierarchical Taxonomy of Psychopathology (HiTOP): A collaborative scale development project. *Assessment*, 29(1), 3–16.

## License

The code is licensed under the MIT License. The questionnaire items in `data/items/` have their own terms:

- HiTOP-SR items © 2024 Hierarchical Taxonomy of Psychopathology Society, licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/); reproduced unchanged from the [HiTOP self-report measures](https://www.hitop-system.org/hitop-self-report-measures).
- PHQ-9 developed by Drs. Robert L. Spitzer, Janet B. W. Williams, Kurt Kroenke and colleagues, with an educational grant from Pfizer Inc. No permission is required to reproduce, translate, display or distribute it.
