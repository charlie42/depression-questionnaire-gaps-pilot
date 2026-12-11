# Depression questionnaire gaps (pilot)

This pilot measures how much of what people describe in a depression forum is covered by two self-report questionnaires: the PHQ-9 (9 items, a depression screener) and the HiTOP-SR (405 items across 76 scales, covering many kinds of psychopathology). Each self-described experience is judged against each questionnaire by a language model. The pilot reports coverage for each questionnaire, which HiTOP-SR scales cover what the PHQ-9 misses, and the themes of the experiences neither covers. The method is an automated first pass at checking the content validity of a questionnaire against people's own descriptions.

- Of 1,579 symptom experiences, the PHQ-9 covers 82% (39% fully) and the HiTOP-SR 85% (40% fully). 116 (7%) are covered by neither; the largest themes among them are alcohol and drug use, worsening of the condition, and confusing or overwhelming emotions.
- Coverage depends on the judging model's threshold: Gemini counted 45% of experiences as uncovered by the HiTOP-SR, Claude Sonnet 12%. The two models rank experiences similarly (polychoric r = 0.80–0.88), and 99% of experiences Gemini counted as covered were also covered by Sonnet; the difference is a stricter cut-off, not disagreement about content. A repeat run with Sonnet agreed with the first on 92–93% of coverage judgements (κ = 0.69–0.76).
- A full run makes about 220 model calls (about 5,400 judgements) and uses about 0.9 million tokens (0.78 million in, 0.13 million out).

## Data

The posts are from r/depression on Reddit in 2018, from the dataset of Low et al. (2020). 400 posts of 300 to 4,000 characters were drawn at random. Usernames are not used.

1. **Extraction.** `deepseek-flash` (thinking enabled) extracted each experience a post describes as a short neutral label and a verbatim quote. This gave 3,156 experiences from 395 posts. Each quote was checked against its post (the longest exact match had to cover at least 90% of the quote); all passed.
2. **Masking.** Condition names, diagnosis terms, subreddit names and medication names were replaced with `[condition]` or `[medication]` before any model saw the text, so that judgements could not rely on them.
3. **Stated cause.** `deepseek-flash` tagged what each experience is attributed to in the post. Experiences attributed to medication, physical illness, coping strategies or life events were excluded, leaving 2,121.

Examples in this README are given as labels rather than quotes, so that they cannot be traced back to a post.

## Method

```mermaid
flowchart LR
    A["400 posts"] --> B["3,156 experiences"]
    B --> C["2,121 after<br/>stated-cause filter"]
    C --> D["1,579 symptoms"]
    D --> E["PHQ-9<br/>all 9 items"]
    D --> F["HiTOP-SR<br/>30 nearest of 405 items"]
    E --> G["116 covered<br/>by neither"]
    F --> G
    G --> H["Themes"]
```

All four steps use Claude Sonnet 5.5 at low effort, without tools, in batches of 20 to 40 experiences.

1. **Symptom filter.** Experiences that describe identity, uncertainty about a diagnosis, attitudes to treatment, interests or life circumstances, rather than a symptom, are excluded. 1,579 remain.
2. **PHQ-9 coverage.** The model sees all 9 items and decides, for each experience, whether a person with this experience would score higher on an item because of it. The answer is `full` (an item captures the core of the experience), `part` (an item captures part of it) or `none`. Items on the same broad topic but about a different difficulty do not count.
3. **HiTOP-SR coverage.** The same prompt and answers. For each experience, `all-mpnet-base-v2` retrieves the 30 most similar of the 405 items, and the model judges those 30. Scale names are not shown.
4. **Themes.** The model proposes themes for the experiences that neither questionnaire covers, then assigns each experience to one theme or to "other". At this step the condition and the questionnaires are not named.

## Results

| | Full | Part | None |
|---|---|---|---|
| PHQ-9 | 615 (39%) | 686 (43%) | 278 (18%) |
| HiTOP-SR | 629 (40%) | 715 (45%) | 235 (15%) |

119 experiences are covered by the PHQ-9 only, 162 by the HiTOP-SR only, and 116 (7%) by neither.

| Experience | PHQ-9 | HiTOP-SR |
|---|---|---|
| Can hardly get through day without crying | full: feeling down, depressed, or hopeless | full: I felt depressed |
| Sees little point carrying on | full: feeling down, depressed, or hopeless; thoughts that you would be better off dead | full: I felt hopeless about the future |
| Too awkward and anxious to meet people | none | full: I was uncomfortable meeting new people |
| Drinking more alcohol | none | none |

The two questionnaires reach similar totals in different ways. One PHQ-9 item, *feeling down, depressed, or hopeless*, covers 528 experiences, and 115 of the 119 PHQ-9-only experiences are partial matches (for example, "Feels discontented"). Of the 162 HiTOP-SR-only experiences, 48 are full matches. 25 of the 76 HiTOP-SR scales cover no experience, and Distress-Dysphoria covers 830.

### HiTOP-SR scales covering PHQ-9 misses

| Scale | Example experience | HiTOP-SR item |
|---|---|---|
| Distress-Dysphoria | Feels stressed and nerve-wracked | I felt nervous and on edge |
| Social Anxiety | Overly shy around strangers | I felt shy around other people |
| Dissociation | Does not feel like real person | I felt like I no longer existed |
| Social Aloofness | Wants to be left alone | I did not feel like spending time with people |
| Emotionality | Feels angry and irritable constantly | I was very irritable |
| Panic | Random daily panic attacks | My heart was racing or pounding |

### Experiences covered by neither questionnaire

Theme names are as proposed by the model.

| Theme | N | Example experiences |
|---|---|---|
| Alcohol and drug use | 11 | Drinking more alcohol; daily substance use last semester |
| Worsening and course of condition | 10 | Recent worsening over past week; [condition] comes in waves |
| Confusing or overwhelming emotions | 10 | Felt many feelings at once; strange unplaceable feeling |
| Difficulty making friends and belonging | 9 | Desperate need to belong; hard time making friends |
| Loneliness and fear of being alone | 8 | Really lonely; fears being completely alone |
| Not knowing what to do or how to cope | 8 | Does not know how to cope; no idea how to deal with this |
| Feeling no one cares or understands | 7 | Doubts anyone genuinely cares; feels nobody listens or cares |
| Obsessive relationship patterns, pushing people away | 7 | Feels insecure and needy; pushed friends away |
| Uncontrollable, all-day symptoms | 7 | No break from condition during day; feels trapped in own thoughts |
| Fear of relapse or permanence | 6 | Fear of relapse persists; scared change might be permanent |
| Needing help and barriers to disclosure | 5 | Terrified to admit problem; feels no outlet |
| Self-neglect, risk-taking and escape urges | 5 | Caring less about health; trying things harmful to mental state |
| School and daily functioning decline | 4 | Schoolwork and exams harder; lacks basic home skills |
| Intrusive thoughts and involuntary physical phenomena | 4 | Longstanding intrusive thoughts; sharp brain pains from thoughts |
| Distorted sense of time | 4 | Time feels stretched; time moves weirdly |
| Fear of abandonment | 3 | Fears friend will abandon me; expects being abandoned |
| Other | 8 | Sees everyone as dumb and stupid |

The HiTOP-SR has no items on alcohol or drug use.

### Effect of the judging model

Steps 1 to 3 were also run with Gemini (`gemini-4-carbon-medium`, medium effort). On the experiences judged by both models, Gemini answered `none` far more often.

| | PHQ-9 | HiTOP-SR |
|---|---|---|
| Experiences judged by both | 1,428 | 945 |
| `none`, Gemini | 43% | 45% |
| `none`, Sonnet | 15% | 12% |
| Agreement, covered or not (Cohen's κ) | 72% (0.37) | 66% (0.27) |
| Disagreements: only Sonnet covered / only Gemini covered | 398 / 8 | 316 / 3 |
| McNemar exact p | < 10⁻¹⁰⁰ | < 10⁻⁸⁰ |
| Bias index (Byrt et al., 1993) | 0.27 | 0.33 |
| Gemini-covered also covered by Sonnet | 99% | 99% |
| Both covered, at least one item in common | 99% | 96% |
| full/part/none: quadratic-weighted κ | 0.62 | 0.48 |
| full/part/none: polychoric r | 0.88 | 0.80 |

Almost all disagreements go one way, and the two models order experiences similarly on full/part/none. Gemini applies a stricter cut-off for what counts as a match.

| Experience | Gemini | Sonnet |
|---|---|---|
| Cried for an hour in class | none | PHQ-9 full: feeling down, depressed, or hopeless |
| Desire to disappear | none | PHQ-9 full: thoughts that you would be better off dead |
| Imagines wrists bleeding | none | HiTOP-SR full: I felt an urge to hurt myself |
| No motivation to finish college | none | HiTOP-SR full: I felt motivated (reverse-keyed) |
| Cannot interact with people | none | HiTOP-SR full: interacting with others was not very important to me |

In a hand-checked sample of 40 experiences, most disagreements were clear matches that Gemini missed, like the first four rows; Sonnet sometimes matched loosely, as in the last row. The number of experiences covered by neither questionnaire therefore depends on where the judging model puts the cut-off.

### Repeat run

The full pipeline was run a second time with the same model (Sonnet, low effort) to check how stable the judgements are.

| | Symptom filter | PHQ-9 | HiTOP-SR |
|---|---|---|---|
| Agreement, covered or not (Cohen's κ) | 97% (0.91) | 93% (0.76) | 92% (0.69) |
| full/part/none: quadratic-weighted κ | | 0.86 | 0.81 |

Disagreements between the two runs go both ways in similar numbers. The second run found 129 experiences covered by neither (first run: 116). Its four largest themes among them (not knowing what to do, loneliness, alcohol and drug use, worsening of the condition) are also themes in the first run.

## Limitations

- Coverage is judged by language models; human coding of a sample is the next step.
- The data come from one forum and one year.
- `part` counts as covered, so coverage includes partial matches.
- For the HiTOP-SR, only the 30 most similar items are judged, so a matching item outside them is not found.
- Themes come from a single run. A rerun with a different prompt wording grouped the same 116 experiences somewhat differently.

## Reproducing the results

The pipeline calls the Claude Code CLI (`claude -p`) with a Claude subscription.

```
pip install -r requirements.txt
python pipeline/run_pipeline.py
python pipeline/summarize_run.py work/runs/claude_sonnet_low
python pipeline/compare_judges.py work/runs/agy_gemini-4-carbon-medium_medium work/runs/claude_sonnet_low
```

`run_pipeline.py` runs steps 1 to 4 and writes to `work/runs/<backend>_<model>_<effort>/`. `--model` and `--effort` select another model; `--backend agy` runs Gemini through the Antigravity CLI. An interrupted run continues from the last completed batch. With 4 parallel calls, steps 1 and 2 take about 2.5 minutes. A full run with Sonnet uses about 220 calls and 0.9 million tokens.

- `pipeline/mask.py`: masking of condition, subreddit and medication terms
- `pipeline/summarize_run.py`: coverage counts and themes for a run
- `pipeline/compare_judges.py`: agreement between two runs (percent and Cohen's κ)
- `pipeline/check_top30_source.py`: check that the item retrieval matches `all-mpnet-base-v2`
- `tests/`: tests of answer parsing and result saving (`pytest`)
- `data/items/`: PHQ-9 and HiTOP-SR items

## References

Low, D. M., Rumker, L., Talkar, T., Torous, J., Cecchi, G., & Ghosh, S. S. (2020). Natural language processing reveals vulnerable mental health support groups and heightened health anxiety on Reddit during COVID-19: Observational study. *Journal of Medical Internet Research*, 22(10), e22635.

Byrt, T., Bishop, J., & Carlin, J. B. (1993). Bias, prevalence and kappa. *Journal of Clinical Epidemiology*, 46(5), 423–429.

## License

This project is licensed under the MIT License.
