"""Mask condition, subreddit, and medication terms before any LLM sees a post or experience."""
import re

CONDITION_TERMS = [
    r"a\.?d\.?h\.?d", r"attention[- ]deficit", r"depression", r"depressive",
    r"anxiety", r"bi-?polar", r"mania", r"manic", r"hypomani[ac]",
    r"autism", r"autistic", r"asd", r"aspergers?", r"ocd", r"ptsd", r"bpd",
    r"gad", r"mdd", r"panic disorder", r"episodes?",
    r"diagnos(?:is|es|ed|e|ing)", r"dx", r"r/\w+",
    r"neurotypical", r"neurodivergent", r"nt", r"hyperactivity", r"inattentive",
    r"disorders?", r"illness(?:es)?", r"mentally ill", r"psych", r"psychiatric",
    r"symptoms?", r"stable", r"stability", r"mixed (?:state|episode)s?",
    r"mental health", r"dsm", r"psychiatrists?", r"pdoc",
    r"therapists?", r"therapy", r"cbt", r"dbt",
]

MEDICATION_TERMS = [
    r"adderall", r"ritalin", r"vyvanse", r"concerta", r"elvanse", r"dexedrine",
    r"focalin", r"strattera", r"methylphenidate", r"amphetamines?",
    r"dexamphetamine", r"stimulants?", r"non-?stimulants?", r"wellbutrin",
    r"bupropion", r"zoloft", r"sertraline", r"prozac", r"fluoxetine",
    r"lexapro", r"escitalopram", r"celexa", r"citalopram", r"paxil",
    r"paroxetine", r"effexor", r"venlafaxine", r"cymbalta", r"duloxetine",
    r"mirtazapine", r"remeron", r"trazodone", r"ssris?", r"snris?", r"maois?",
    r"antidepressants?", r"xanax", r"alprazolam", r"klonopin", r"clonazepam",
    r"ativan", r"lorazepam", r"valium", r"diazepam", r"benzos?",
    r"benzodiazepines?", r"buspar", r"buspirone", r"hydroxyzine",
    r"propranolol", r"lithium", r"lamictal", r"lamotrigine", r"depakote",
    r"valproate", r"seroquel", r"quetiapine", r"abilify", r"aripiprazole",
    r"latuda", r"lurasidone", r"zyprexa", r"olanzapine", r"risperdal",
    r"risperidone", r"antipsychotics?", r"mood stabili[sz]ers?", r"guanfacine",
    r"intuniv", r"clonidine", r"\d+ ?mg", r"meds?", r"medications?",
    r"medicated", r"unmedicated", r"mg", r"dosage", r"doses?", r"prescri\w*",
]

_COND_RE = re.compile(r"\b(?:" + "|".join(CONDITION_TERMS) + r")\b", re.I)
_MED_RE = re.compile(r"\b(?:" + "|".join(MEDICATION_TERMS) + r")\b", re.I)
_ADD_RE = re.compile(r"\bADD\b")


def mask(text: str) -> str:
    """Replace condition and medication mentions with [condition] / [medication]."""
    text = _ADD_RE.sub("[condition]", str(text))
    text = _MED_RE.sub("[medication]", text)
    return _COND_RE.sub("[condition]", text)
