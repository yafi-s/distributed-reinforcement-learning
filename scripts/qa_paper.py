"""Build the eleven-page passage-QA companion from checked records."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from hedge.wire import check, read

from .qa_cost import break_even, recorded
from .qa_graphics import (
    BLUE,
    BOLD,
    FONT,
    GRID,
    INK,
    MONO,
    MUTED,
    RUST,
    SERIF,
    TEAL,
    WASH,
    WIDTH,
    Pen,
    case,
    curves,
    effects,
    fonts,
    interval_text,
    signed,
)
from .results import DATA, PAPER

PAGES = 11
PROJECT = "github.com/yafi-s/distributed-reinforcement-learning"
SIZE = (612, 792)
TITLES = dict(
    base="Frozen",
    uniform="Preselect",
    race="Race",
    audit="Audit",
    permuted="Permuted",
    census="Census",
)
RULES = ("uniform", "race", "audit")
ALL = (*RULES, "permuted", "census")
STOPS = ("steps", "work")
END = {"steps": "192 updates", "work": "Token cap"}


def val(v, places=2):
    return f"{v:,.{places}f}"


def pct(v, places=2):
    return val(v, places) + "%"


def dated(c, name, index):
    """Repeat the study name and page number if a page circulates alone."""
    c.bookmarkPage(f"page-{index}")
    c.addOutlineEntry(name, f"page-{index}")
    p = Pen(c, 48, SIZE[1])
    p.rect(0, 21, 3.5, 10, TEAL)
    p.text(10, 30, "HEDGED ROLLOUTS", 9.0, INK, BOLD)
    p.text(123, 30, " /   Passage question answering", 9.0, MUTED)
    p.text(WIDTH, 30, name.upper(), 8.6, TEAL, BOLD, "right", width=219)
    p.line(0, 40, WIDTH, 40, GRID, 0.85)
    p.line(0, 747, WIDTH, 747, GRID, 0.85)
    p.text(0, 764, "Working paper    /    December 2026", 8.3, MUTED)
    p.text(428, 764, PROJECT, 8.2, BLUE, FONT, "right", width=239)
    c.linkURL(
        "https://" + PROJECT,
        (p.x + 190, p.y - 767, p.x + 430, p.y - 756),
        relative=0,
        thickness=0,
    )
    p.text(WIDTH, 764, f"{index:02d}   /   {PAGES:02d}", 8.5, INK, MONO, "right")
    return p


def heading(p, title, size=22.4):
    p.text(0, 75, title, size, INK, "QAReadingBold", width=WIDTH)


def subhead(p, y, label):
    p.text(0, y, label, 12.3, TEAL, BOLD, width=WIDTH)


def body(p, y, text, *, x=0, w=WIDTH, size=9.8, lead=14.5, limit=735, face=SERIF, color=INK):
    style = ParagraphStyle(
        "study",
        fontName=face,
        fontSize=size,
        leading=lead,
        textColor=color,
        splitLongWords=False,
        spaceBefore=0,
        spaceAfter=0,
        allowOrphans=1,
        allowWidows=1,
    )
    a = Paragraph(text, style)
    _, h = a.wrap(w, 1000)
    bottom = y + h
    check(bottom <= limit + 0.1, f"Copy ends at {bottom:.1f}, past {limit}. {text[:58]}")
    a.drawOn(p.c, p.x + x, p.y - bottom)
    return bottom


def note(p, y, text, limit=735):
    return body(p, y, text, size=8.7, lead=12.3, limit=limit, face=FONT, color=MUTED)


def table(p, y, headers, rows, widths, *, height=20, size=9.0, head=8.0, left=1, lines=()):
    check(sum(widths) == WIDTH and len(widths) == len(headers), "Bad column widths")
    edges = [sum(widths[:i]) for i in range(len(headers) + 1)]

    def draw(yy, values, header=False):
        for j, (t, width) in enumerate(zip(values, widths, strict=True)):
            align = "left" if j < left else "right"
            x = edges[j] + 5 if j < left else edges[j + 1] - 5
            font = BOLD if header else FONT if j < left else MONO
            tone = (
                INK
                if header
                else RUST
                if j == 0 and t == "Race"
                else TEAL
                if j == 0 and t == "Audit"
                else INK
            )
            p.text(x, yy, str(t), head if header else size, tone, font, align, width=width - 9)

    p.line(0, y, WIDTH, y, INK, 0.85)
    draw(y + 13, headers, True)
    yy = y + 19
    p.line(0, yy, WIDTH, yy, INK, 0.65)
    for i, row in enumerate(rows):
        if i % 2 == 1:
            p.rect(0, yy, WIDTH, height, WASH)
        if i in lines:
            p.line(0, yy, WIDTH, yy, GRID, 0.9)
        draw(yy + height / 2 + 3.2, row)
        yy += height
    p.line(0, yy, WIDTH, yy, INK, 0.65)
    return yy


def primary(q, budget, arm="race", base="uniform"):
    return next(
        x for x in q["primary"] if (x["budget"], x["arm"], x["reference"]) == (budget, arm, base)
    )


def at(q, arm, budget="steps", cohort="main"):
    if arm.startswith("base"):
        return q["controls"][arm][cohort]
    return q["results"][arm + "-" + budget][cohort]


def overview(p, q, live):
    heading(p, "When the fastest answers train the model", 21.2)
    p.text(
        1,
        98,
        "A matched experiment with online policy gradients and a pretrained text generator",
        10.7,
        MUTED,
        FONT,
        width=WIDTH,
    )
    x, y = [primary(q, b)["paired"] for b in STOPS]
    body(
        p,
        119,
        "Which four answers should a learner use if it can start eight? We adapted FLAN-T5-small "
        "under five rules with 20 paired seeds and tested on 9,889 SQuAD questions. Taking the "
        "first four to finish instead of choosing four before launch changed sampled exact match "
        f"by <b>{signed(x['mean'])} percentage points</b> at 192 updates and <b>{signed(y['mean'])} points</b> "
        "under a common token cap. <b>All six simultaneous 95% intervals include zero.</b> "
        "We cannot establish a ranking or equivalence among the three primary rules.",
        limit=211,
    )
    subhead(p, 232, "Why finishing earlier can cost more")
    body(
        p,
        243,
        "An answer earns one point for a complete match. The learner compares each reward with "
        "the mean of its group. If all four miss, every score weight is zero. In the example below, "
        "each of the three matches names both factors. The earliest four name only one.",
        limit=302,
    )
    case(p.at(0, 316))
    note(
        p,
        536,
        "<b>Figure 1.</b> A selected rehearsal question, paraphrased. Numbers identify the original "
        "draws. Each tick generates one token per active answer. Out of all 70 possible sets of four, "
        "65 give mixed rewards. The race always gives four misses here. This example is outside the "
        "main study. Recover the recorded weights with <b>make qa-case</b>.",
        limit=602,
    )
    subhead(p, 622, "What the baselines reveal")
    body(
        p,
        634,
        f"At 192 updates, preselection reached {pct(at(q, 'uniform')['em'])} at temperature one. "
        "Simply lowering the frozen model’s temperature to 0.25 yielded "
        f"<b>{pct(at(q, 'base-t0.25')['em'])}</b>, above the mean of each trained rule sampled at "
        "temperature one. We also tested randomized continuation and a separate three-step "
        "implementation with real cancellation. The main experiment models token work. "
        "All runs used a CPU workspace. FLAN has prior exposure to SQuAD. We held these "
        "articles out of adaptation.",
        limit=732,
    )


def design_page(p, q, live):
    heading(p, "2   What is held constant?")
    body(
        p,
        94,
        "Each question gets eight independent random tapes at a fixed policy. On each tape, sample "
        "from all 32,128 logits at temperature one until EOS or action 20. The verifier requires EOS, "
        "no other special or unmapped token, and a nonempty normalized match to any reference. "
        "Lowercase, delete ASCII punctuation and English articles, then collapse whitespace [4].",
        limit=169,
    )
    subhead(p, 188, "Target and correction")
    body(
        p,
        199,
        "Let G(S) be the mean over four answers of their sequence log-probability gradients weighted "
        "by standardized binary rewards. Use the population standard deviation and set constant "
        "groups to zero. This is an on-policy relative-reward update [1]. We take a single fresh "
        "step, with no replay, probability-ratio clipping, KL penalty or supervised objective.",
        limit=275,
    )
    yy = table(
        p,
        286,
        ["Rule", "Information used for the raw update"],
        [
            ["Preselect", "G(U) on a uniform group U chosen before seeing any tokens."],
            ["Race", "G(H) on the earliest four H. Break ties with an independent permutation."],
            ["Audit", "Start with H. On a fair coin, also finish the planned late answers U ∖ H."],
            ["Permuted", "Randomly reassign durations across the eight answers before racing."],
            ["Census", "Average G(S) over every one of the 70 groups of four."],
        ],
        [94, 422],
        height=19,
        size=9.0,
        left=2,
    )
    body(
        p,
        yy + 12,
        "Let R be the average of G(S) over plans with exactly the observed late members of U. "
        "The conditional expectation averages out which early answers were in U [6]. "
        "For an independent continuation coin C in {0, 1}, Audit uses",
        limit=463,
    )
    p.rect(0, 474, WIDTH, 30, WASH)
    p.text(258, 494, "G(Audit) = 0.5 G(H) + 2 C [ R − 0.5 G(H) ]", 11.7, INK, MONO, "center")
    body(
        p,
        515,
        "At fixed answers, plan and ties, averaging over C gives R by inverse probability weighting [7]. "
        "Averaging over plans gives Census, the conditional mean of Preselect. This identity needs "
        "the draws to be unaffected by the decision to continue. Clipping and AdamW can change "
        "the expected update. Subsequent policies can therefore differ.",
        limit=587,
    )
    subhead(p, 607, "Training recipe")
    body(
        p,
        618,
        "Freeze all 76,961,152 FLAN-T5-small parameters [2]. Fit 163,840 LoRA parameters [3] of "
        "rank eight and scale two on five projections per block in the last four decoder blocks. "
        "Pair adapter initialization, questions and all random tapes across the five arms. Use eight "
        "questions per update, without replacement across 192 steps within a seed. Apply global "
        "gradient clipping at one and AdamW with rate 0.003, default moments and zero weight decay. "
        "Disable dropout. Sequences include the stop action in the loss and token count.",
    )


def estimates_page(p, q, live):
    heading(p, "3   Six paired comparisons")
    body(
        p,
        92,
        "Each score gives equal weight to four unscreened samples per question. All arms share "
        "the evaluation tapes. Each dot is a difference between two fits on one training seed, "
        "averaged over the same 9,889 questions. A negative value favors the second rule.",
        limit=141,
    )
    effects(p.at(0, 153), q["primary"])
    rows = []
    for arm in ALL:
        cost = q["training"]["work"].get(arm)
        rows.append(
            [
                TITLES[arm],
                pct(at(q, arm)["em"]),
                pct(at(q, arm, "work")["em"]) if cost else "—",
                val(cost["mean_steps"], 1) if cost else "—",
                val(cost["charge"], 0) if cost else "—",
                val(q["training"]["fits"][arm]["work"], 0) if cost else "—",
            ]
        )
    table(
        p,
        448,
        ["Rule", "192 steps", "At cap", "Cap steps", "Cap tokens", "Full tokens"],
        rows,
        [94, 80, 76, 83, 92, 91],
        height=18.5,
    )
    note(
        p,
        571,
        "<b>Table 1.</b> Mean exact match and charged decode tokens. We keep the last whole "
        "update within 23,700 tokens. Full tokens cover 192 steps. Shuffling durations has no "
        "physical cost interpretation. The main experiment physically generates the whole pool.",
        limit=616,
    )
    subhead(p, 638, "How to read the intervals")
    body(
        p,
        649,
        "The simultaneous 95% intervals use paired standard errors over 20 seeds and Student’s "
        "t quantile at 1 − 0.05/12 with 19 degrees of freedom. They condition on the questions, "
        "sample tapes, base checkpoint and training recipe. The guarantee assumes the paired t "
        "model. Two unusually large losses motivate Appendix B. For sensitivity to the "
        "article mix, see the crossed bootstrap on page 6.",
    )


def selection_page(p, q, live):
    heading(p, "4   What the scheduler filters out")
    m = q["training"]
    rep = m["replay"]
    body(
        p,
        93,
        "We replayed both rules on the same 30,720 pools from the Preselect trajectories. On each "
        "pool we integrate over all plans and all ties at the fourth finish. This isolates the "
        "immediate effect of changing the rule, before any difference in the next policy.",
        limit=146,
    )
    rows = []
    for name, key in (
        ("Answers correct (%)", "em"),
        ("Mixed rewards (%)", "mixed"),
        ("Ticks to last finish", "barrier"),
        ("Tokens charged", "tokens"),
    ):
        r = rep[key]
        rows.append([name, val(r["uniform"]), val(r["race"]), interval_text(r["delta"])])
    table(
        p,
        157,
        ["Per question", "Preselect", "Race", "Race minus Preselect"],
        rows,
        [157, 85, 78, 196],
        height=19,
    )
    note(
        p,
        264,
        "<b>Table 2.</b> Pointwise 95% intervals across training seeds. Every unfinished ticket costs "
        "one token per tick until cancellation. Preselect starts four tickets. Race starts eight. "
        "A mixed group has at least one correct and at least one incorrect answer.",
        limit=310,
    )
    t = m["transitions"]
    body(
        p,
        328,
        f"Of all groups, <b>{pct(t['mixed_to_wrong']['mean'])}</b> changed from mixed to all wrong "
        f"and <b>{pct(t['mixed_to_right']['mean'])}</b> from mixed to all right. In the other direction, "
        f"<b>{pct(t['constant_to_mixed']['mean'])}</b> changed from constant to mixed. A falling mixed "
        "rate alone cannot show whether the retained answers improved. These joint rates average "
        "independent plan and tie choices within each pool.",
        limit=407,
    )
    subhead(p, 428, "What the training trajectories look like")
    curves(p.at(0, 447), m["curves"])
    note(
        p,
        620,
        "<b>Figure 3.</b> Means over all eight potential draws before applying the mask, then over "
        "20 seeds. These are training questions. Blocks are disjoint and unsmoothed. The curves "
        "are descriptive, with no selection of the best step.",
        limit=668,
    )
    a, r, u = [m["fits"][k] for k in ("audit", "race", "uniform")]
    body(
        p,
        684,
        f"Audit used {val(a['observed'])} graded answers per question on average. The fraction "
        f"of questions with nonzero weights was {pct(u['active'])} for Preselect, "
        f"{pct(r['active'])} for Race and {pct(a['active'])} for Audit.",
    )


def decoding_page(p, q, live):
    heading(p, "5   A cheaper comparison")
    body(
        p,
        94,
        "Sampling at temperature one leaves room for improvement simply by concentrating the "
        "response distribution. A pilot result prompted a second comparison before the main "
        "experiment. Keep the pretrained weights fixed, lower the temperature and reuse the same "
        "per-token uniforms. Also score a separate greedy answer.",
        limit=162,
    )
    rows = []
    for k, label in (
        ("base", "Frozen 1.00"),
        ("base-t0.8", "Frozen 0.80"),
        ("base-t0.5", "Frozen 0.50"),
        ("base-t0.25", "Frozen 0.25"),
        *((name, TITLES[name]) for name in ALL),
    ):
        d = at(q, k)
        rows.append(
            [
                label,
                *[val(d[x]) for x in ("em", "greedy", "f1", "repeat", "agree_greedy", "length")],
            ]
        )
    table(
        p,
        176,
        ["Policy", "EM", "Greedy", "F1", "Repeat", "Agree", "Tokens"],
        rows,
        [114, 62, 68, 62, 72, 69, 69],
        height=19,
        lines=(4,),
    )
    note(
        p,
        377,
        "<b>Table 3.</b> Full panel, 192 updates. EM is sampled strict exact match. Greedy uses the "
        "same grading rule. F1 takes the best reference word overlap. Repeat is agreement on "
        "exact tokens over six pairs of samples. Agree compares each sample to greedy. All are on "
        "a 0–100 scale. Tokens is the mean sampled answer length, including EOS.",
        limit=440,
    )
    b, u = at(q, "base"), at(q, "uniform")

    def delta(k):
        return signed(u[k] - b[k])

    subhead(p, 462, "What changes with adaptation?")
    body(
        p,
        473,
        f"Preselect changed sampled exact match by <b>{delta('em')} points</b> versus the frozen "
        f"model at temperature one. The change in greedy exact match was <b>{delta('greedy')} "
        f"points</b>. Pairwise repetition changed by {delta('repeat')} points. An unchanged model "
        f"at temperature 0.25 reached {pct(at(q, 'base-t0.25')['em'])} sampled exact match. These "
        "comparisons describe concentration and accuracy. They do not identify a training mechanism.",
        limit=562,
    )
    subhead(p, 584, "Scoring sensitivity")
    a = at(q, "race")
    qn = q["size"]["cohorts"]["main"]["questions"]
    oracle = q["constants"]["oracle_constant_hits"]
    mode = q["constants"]["training_mode_hits"]
    body(
        p,
        595,
        f"Race minus Preselect was {signed(a['text_em'] - u['text_em'])} points when we stripped "
        "special tokens and scored text even at the cap. "
        f"Preselect hit the 20-action cap without EOS on {pct(u['capped'])} of samples. Race did "
        f"so on {pct(a['capped'])}. A model emitting the most frequent normalized first answer in "
        f"the training pool could match {mode:,} of {qn:,} questions. Even choosing the best "
        f"single nonempty normalized answer with validation labels could match only {oracle:,}.",
        limit=725,
    )


def transfer_page(p, q, live):
    heading(p, "6   Which questions are we measuring?")
    subhead(p, 105, "Vary the mix of articles")
    body(
        p,
        116,
        "We resampled the 20 training seeds and 48 whole SQuAD articles independently, keeping "
        "arms paired and weighting questions equally in each of 20,000 replicates [8]. Table 4 "
        "gives pointwise percentile ranges for the same six differences, in percentage points.",
        limit=164,
    )
    grouped = []
    for b in STOPS:
        row = [END[b]]
        for contrast in (x for x in q["primary"] if x["budget"] == b):
            ci = contrast["crossed"]
            row.append(f"[{signed(ci['low'])}, {signed(ci['high'])}]")
        grouped.append(row)
    table(
        p,
        178,
        ["Budget", "Race − Preselect", "Audit − Race", "Audit − Preselect"],
        grouped,
        [108, 136, 136, 136],
        height=18,
    )
    subhead(p, 262, "Change the reference length or question source")
    cohorts = q["size"]["cohorts"]
    rows = []
    for k, label in (
        ("short", "Short"),
        ("long", "Long"),
        ("regular", "Matched SQuAD"),
        ("adversarial", "AdversarialQA"),
    ):
        u, r = [at(q, arm, cohort=k) for arm in RULES[:2]]
        rows.append(
            [
                label,
                val(cohorts[k]["questions"], 0),
                val(cohorts[k]["mean_references"]),
                val(u["em"]),
                val(r["em"]),
                signed(r["em"] - u["em"]),
                signed(r["first"] - u["first"]),
            ]
        )
    table(
        p,
        276,
        ["Set", "N", "Refs", "Preselect", "Race", "Gap", "First gap"],
        rows,
        [108, 59, 52, 78, 69, 72, 78],
        height=17.5,
        lines=(2,),
    )
    note(
        p,
        376,
        "<b>Table 5.</b> At 192 updates. Short means a shortest normalized reference of at most two "
        "words. Refs is the mean annotation count. Gaps are Race minus Preselect points using "
        "all references or just the first. Matched rows change the question source while holding "
        "391 passages and article titles fixed [4, 5]. The SQuAD rows also enter the main sample.",
        limit=439,
    )
    x = q["interactions"]["steps"]
    body(
        p,
        450,
        f"The longer-minus-shorter difference in gaps was {interval_text(x['long-short/em'])} "
        f"points. The adversarial-minus-ordinary difference was "
        f"{interval_text(x['adversarial-regular/em'])}. These exploratory 95% intervals pair "
        "seeds. Question difficulty and annotation conventions can both change.",
        limit=516,
    )
    subhead(p, 538, "Change the passage itself")
    year = q["years"]
    rows = []
    for arm in ("base", *RULES):
        d = year["sampled"]["rates"][arm]
        rows.append(
            [
                TITLES[arm],
                *[val(d[k]) for k in ("original", "updated", "stale", "paired", "unprompted")],
            ]
        )
    table(
        p,
        553,
        ["Policy", "Original", "Edited", "Stale", "Both", "No passage"],
        rows,
        [108, 81, 80, 75, 73, 99],
        height=17,
    )
    note(
        p,
        654,
        f"<b>Table 6.</b> We changed a single unambiguous year on {year['questions']} inputs, preserving "
        "input and target token counts. Entries are percentages. Edited scores the new year. Stale "
        "scores the old year after the change. Both requires the two correct answers on the same tape. "
        "No passage scores the original year without context. This exploratory reading check cannot "
        f"rule out memorization. Rebatching changed {year['disagreements']:,} of "
        f"{year['original_rechecks']:,} original correctness labels.",
    )


def stream_page(p, q, live):
    heading(p, "7   What did the decoder actually cancel?", 20.4)
    body(
        p,
        94,
        "The main experiment completed every answer before masking rewards. In a separate software "
        "check we actually stopped decoding unfinished tickets. We used three updates of eight pilot "
        "questions per rule on one rehearsal seed, at learning rate 0.001. Both paths used the same "
        "questions, starting weights and random tapes. The scheduler saw only finish events.",
        limit=174,
    )
    subhead(p, 190, "A ticket can finish without being graded")
    rows = []
    for arm in RULES:
        t = live["training"][arm]
        rows.append(
            [
                TITLES[arm],
                *[
                    val(t[k], 0)
                    for k in (
                        "unlaunched",
                        "canceled",
                        "completed",
                        "visible",
                        "tokens",
                        "masked_charge",
                    )
                ],
            ]
        )
    table(
        p,
        204,
        ["Rule", "Unstarted", "Canceled", "Finished", "Graded", "Live tokens", "Modeled"],
        rows,
        [97, 74, 70, 66, 59, 78, 72],
        height=21,
    )
    note(
        p,
        299,
        "<b>Table 7.</b> Each row has 192 potential answers. Some ties at the fourth completion finish "
        "without joining the selected group. The last two columns compare tokens generated by the "
        "live implementation with the charges assigned to the full pools under the same rule.",
        limit=361,
    )
    t = live["training"]
    n = sum(v["matched_labels"] for v in t.values())
    body(
        p,
        373,
        f"The two implementations agreed on all {n} visible rewards. Yet the first weight digest "
        "differed after one update for Preselect and Audit and after two for Race. Audit generated "
        f"{t['audit']['tokens'] - t['audit']['masked_charge']} more tokens than the corresponding "
        "masked charge. Smaller batches can change floating-point reductions. Agreement on labels "
        "does not establish identical gradients or long-run training performance.",
        limit=466,
    )
    subhead(p, 482, "Two checks of numerical correctness")
    parity = read(DATA / "qa/pilot/parity.json")
    count = sum(x["tokens"] for x in parity.values())
    errors = max(x["relative_gradient_l2"] for x in parity.values())
    body(
        p,
        495,
        "<b>Decode and differentiate.</b> A node in the prefix tree can serve tickets with the same "
        "question and preceding tokens. The next random draw stays independent for each ticket. On "
        f"two small batches a standard T5 forward agreed on all {count} actions, including a check "
        f"with nonzero adapter residuals. Relative gradient error was at most {errors * 1e6:.2f} "
        "parts per million to two decimals. This test used fixed upstream weights.",
        limit=587,
    )
    body(
        p,
        600,
        "<b>Interrupt and resume.</b> In a separate execution we stopped the rehearsal process after "
        "writing the second Race checkpoint and before committing its new pointer. A new process "
        "restored two updates for Preselect and one each for Race and Audit. All three training "
        "traces and six adapter files matched the reference. This tests local process failure. Loss "
        "of the underlying disk would also destroy the journal.",
        limit=691,
    )
    note(
        p,
        705,
        "Run <b>make qa-stream-quick</b> for live stops and <b>python -m examples.qa_recover</b> for the interruption.",
        limit=739,
    )


def order_page(p, q, live):
    heading(p, "8   Same facts, different answer")
    results = read(DATA / "qa/order/summary.json")["tasks"]
    lookup = results["lookup"]["means"]
    base, fit = lookup["base"], lookup["uniform"]
    body(
        p,
        93,
        f"On a controlled lookup task, average accuracy rose from <b>{pct(base['correct'])}</b> "
        f"for the frozen model to <b>{pct(fit['correct'])}</b> after Preselect training. Yet "
        "the fraction of questions answered correctly in every sentence order fell from "
        f"<b>{pct(base['all_correct'])}</b> to <b>{pct(fit['all_correct'])}</b>. "
        "How can both be true?",
        limit=155,
    )
    subhead(p, 178, "Which library hosted nine workshops in June?")
    body(
        p,
        190,
        "Willow hosted three workshops, Meadow six and Lakeview nine. We presented each fact "
        "as a sentence. In this selected example, putting Lakeview last or first changed the "
        "answer from one Race adapter. Other adapters kept their answer.",
        limit=242,
    )
    from hedge.wire import unpack

    answers = [
        unpack(DATA / "qa/order" / (name + ".json.gz"))["answers"]
        for name in ("base", "702-uniform-steps", "702-race-steps", "702-audit-steps")
    ]
    orders = ("Willow, Meadow, Lakeview", "Lakeview, Meadow, Willow")
    table(
        p,
        255,
        ["Sentence order", "Frozen", "Preselect", "Race", "Audit"],
        [
            [text, *[a[i].removesuffix(" Library") for a in answers]]
            for text, i in zip(orders, (18, 23), strict=True)
        ],
        [174, 85, 86, 85, 86],
        height=18,
    )
    note(
        p,
        320,
        "<b>Table 8.</b> Native greedy answers, shortened to the name, for seed 702 at 192 updates "
        "and the common frozen model. The correct answer is Lakeview in both orders. The offline "
        "explorer includes every original answer and lets the reader change both the order and the facts.",
        limit=367,
    )
    rows = []
    for kind, title in [("lookup", "Lookup"), ("comparison", "Fewest or most")]:
        for arm in ("base", *RULES):
            m = results[kind]["means"][arm]
            rows.append(
                [
                    title if arm == "base" else "",
                    TITLES[arm],
                    *[
                        val(m[k])
                        for k in (
                            "correct",
                            "first",
                            "target_first",
                            "target_last",
                            "all_correct",
                            "all_assignments",
                        )
                    ],
                ]
            )
    table(
        p,
        383,
        ["Question", "Model", "Avg.", "First", "If first", "If last", "Orders", "Counts"],
        rows,
        [92, 72, 50, 53, 60, 55, 66, 68],
        lines=(4,),
        height=16.5,
        left=2,
    )
    note(
        p,
        545,
        "<b>Table 9.</b> Percentages across four invented domains. First is how often the model "
        "named the first entity. If first and If last are accuracies when the target was first or last. "
        "Orders requires success in all six sentence orders. Counts is a post hoc check that instead "
        "fixes name order and changes which name owns which count in all six ways.",
        limit=603,
    )
    gap = results["lookup"]["comparisons"]["all_correct"]["race_uniform"]
    body(
        p,
        619,
        "A failed example on seed 701 motivated this exploratory test. We excluded that seed and "
        "passage and fixed the 576 prompts before decoding. Each of the other 19 seeds contributes "
        "one fitted model per rule. On lookup the Race minus Preselect difference for all orders "
        f"was {interval_text(gap)} points, with a pointwise 95% interval across those seeds. "
        "The change from the frozen model is clearer than the difference between these schedulers. "
        "These templates cannot establish how often order matters in ordinary passages.",
        limit=735,
    )


def details_page(p, q, live):
    heading(p, "9   Scope and reproducibility")
    subhead(p, 103, "Data, exposure and model selection")
    body(
        p,
        115,
        "We used SQuAD 1.1 training articles for adaptation. A fixed hash order reserved 16 articles "
        "for a pilot, eight for tuning and 418 for the main fits. We removed repeated questions across "
        "partitions and checked article and passage separation. Inputs over 320 tokens were excluded. "
        "This left 76,874 fitting questions and 9,889 of 10,570 validation questions. The 20 seeds "
        f"used {q['size']['overlap']['questions']:,} distinct training IDs. FLAN includes "
        "SQuAD tasks [9]. Prior exposure to individual validation examples remains unknown.",
        limit=210,
    )
    body(
        p,
        221,
        "On three pilot seeds we compared learning rates 0.0003, 0.001 and 0.003 using Preselect. "
        "The last gave the most hits on 256 tuning questions after 64 updates. We used that rate for "
        "every rule. The work cap is twice the median winning pilot cost rounded down to hundreds. "
        "Rate selection may favor Preselect. No held-out score selected a checkpoint.",
        limit=307,
    )
    subhead(p, 326, "How to check the study")
    body(
        p,
        338,
        "We recorded plans locally before fitting and added concentration, passage edits and a "
        "live rehearsal before validation scoring. The training records became public during "
        "scoring. There was no external preregistration. Longer live fits, rate sensitivity, "
        "a gradient probe and isolated timings remain proposals. See docs/qa-log.md and the "
        "original systems study in paper/main.pdf.",
        limit=412,
    )
    p.rect(0, 424, WIDTH, 67, WASH)
    for i, (cmd, label) in enumerate(
        (
            ("make qa-verify", "Rebuild the statistics with NumPy and SciPy."),
            ("make qa-quick", "Train five short fits and check 1,600 answers."),
            ("make qa-reproduce", "Refit one full policy and score three batches."),
        )
    ):
        p.text(10, 441 + 19 * i, cmd, 9.3, TEAL, MONO)
        p.text(174, 441 + 19 * i, label, 9.2, INK, FONT, width=331)
    note(
        p,
        505,
        "See docs/qa-reproduce.md for the locked CPU environment, pinned downloads and full "
        "retraining commands. Built with the assistance of AI. This working paper has no external peer review.",
        limit=553,
    )
    subhead(p, 574, "References and source definitions")
    refs = [
        ("Shao et al. (2024). DeepSeekMath. Group relative policy optimization.", "2402.03300"),
        ("Chung et al. (2022). Scaling Instruction-Finetuned Language Models.", "2210.11416"),
        ("Hu et al. (2021). LoRA. Low-rank adaptation of large language models.", "2106.09685"),
        ("Rajpurkar et al. (2016). SQuAD. Machine comprehension of text.", "1606.05250"),
        ("Bartolo et al. (2020). Beat the AI. Adversarial reading comprehension.", "2002.00293"),
        (
            "Blackwell (1947). Conditional expectation and unbiased sequential estimation.",
            "10.1214/aoms/1177730497",
        ),
        (
            "Horvitz and Thompson (1952). Sampling without replacement.",
            "10.1080/01621459.1952.10483446",
        ),
        ("Owen (2007). The pigeonhole bootstrap.", "10.1214/07-AOAS122"),
        ("Google Research. Flan v2 SQuAD task and validation assignment.", "FLAN • e9e4ec6"),
    ]
    for i, (title, work) in enumerate(refs):
        y = 594 + i * 16.3
        p.text(0, y, f"[{i + 1}]", 8.2, MUTED, MONO)
        p.text(21, y, title, 8.4, INK, FONT, width=344)
        if work.startswith("FLAN"):
            url = "https://github.com/google-research/FLAN/blob/e9e4ec6e2701182c7a91af176f705310da541277/flan/v2/task_configs_v1.py#L767-L775"
        else:
            doi = work.startswith("10.")
            url = ("https://doi.org/" if doi else "https://arxiv.org/abs/") + work
            if not doi:
                work = "arXiv " + work
        p.text(WIDTH, y, work, 7.95, BLUE, MONO, "right", width=146)
        p.c.linkURL(
            url, (p.x + 366, p.y - y - 2, p.x + WIDTH, p.y - y + 9), relative=0, thickness=0
        )


def cost_page(p, q, live):
    """Exploratory replay of training lengths, independent of the QA test panel."""
    r = recorded()
    early, tied = r["cells"][100]
    totals = [a + b for a, b in zip(early, tied, strict=True)]
    n = r["comparisons"]
    kept = r["retained"] / n
    lost = r["discarded"] / n
    pre = r["preselect"] / n
    cross = break_even(r)
    heading(p, "A   The price of discarded tokens")
    body(
        p,
        95,
        f"Race finished earlier in {sum(early) / n:.2%} of comparisons. In <b>{early[2] / sum(early):.2%} "
        "of those earlier finishes</b>, it spent more tokens. To count both events on the same "
        f"draws, we kept the {r['pools']:,} pools from Preselect training fixed and compared the "
        "race with all 70 ways to choose four answers from each pool.",
        limit=160,
    )
    table(
        p,
        172,
        ("Race finishes", "Costs less", "Same cost", "Costs more", "All plans"),
        [
            (name, *(f"{v:,}" for v in counts), f"{sum(counts):,}")
            for name, counts in (("Earlier", early), ("On the same tick", tied), ("Total", totals))
        ],
        [133, 89, 89, 101, 104],
        lines=(2,),
    )
    note(
        p,
        262,
        "<b>Table 10.</b> Every generated token has unit cost here. Each count is an exact sum over "
        "plan choices on recorded pools. Comparisons on one pool share answers. The 20 fitted "
        "seeds remain the units of replication.",
        limit=308,
    )
    subhead(p, 324, "Why the zeros are inevitable")
    body(
        p,
        336,
        "Each active ticket writes one token per tick. Let t be the fourth shortest length. "
        "All four discarded tickets have written t tokens by the time Race stops, including "
        "any tied at the cutoff. Race pays 4t plus the winners’ lengths. A preselected set "
        "that finishes on that same tick can cost at most 4t in total. Ties can change the "
        "rewards that count, but they cannot change this bill.",
        limit=413,
    )
    subhead(p, 436, "What would it take to break even?")
    p.text(1, 458, "Mean charge per question  /  retained-token units", 8.4, MUTED, BOLD)

    def x(c):
        return 28 + 390 * c

    def y(units):
        return 596 - (units - 15) * 4.9

    for units in (15, 20, 25, 30, 35, 40):
        p.line(x(0), y(units), x(1), y(units), GRID)
        p.text(20, y(units) + 3, str(units), 8.2, MUTED, MONO, "right")
    for i in range(5):
        p.text(x(i / 4), 611, f"{i * 25}%", 8.2, MUTED, MONO, "center")
    p.line(x(0), y(kept), x(1), y(kept + lost), RUST, 1.9)
    p.line(x(0), y(pre), x(1), y(pre), TEAL, 1.9)
    p.line(x(cross), y(pre), x(cross), y(40), INK, 0.85, dash=True)
    p.dot(x(cross), y(pre), 3.4, INK)
    p.text(x(cross) + 7, y(37), f"{cross:.2%}", 9.1, INK, BOLD)
    for name, value, tone in (("Preselect", pre, TEAL), ("Race", kept + lost, RUST)):
        p.dot(x(1), y(value), 2.6, tone)
        p.text(430, y(value) - 1, name, 9.1, tone, BOLD)
        p.text(430, y(value) + 12, val(value), 9.1, tone, MONO)
    p.text(
        x(0.5),
        630,
        "Price of a discarded token relative to a retained one",
        8.6,
        MUTED,
        FONT,
        "center",
    )
    note(
        p,
        648,
        f"<b>Figure 4.</b> Race keeps {kept:.2f} tokens and discards {lost:.2f} per question on average. "
        f"At a relative price c, its mean charge is {kept:.2f} + {lost:.2f} × c, up to rounding. "
        "We solve for equal totals before rounding. The main study uses 100%. This exploratory "
        "calculation changes only the accounting, holding all answers and finishing times fixed. "
        "It excludes shared computation, queues and batching. Rebuild with <b>python -m scripts.qa_cost</b>.",
        limit=735,
    )


def limit_page(p, q, live):
    heading(p, "B   Would more time rescue a miss?")
    extra = read(DATA / "qa/tail/summary.json")
    breaks = extra["disagreements"]
    follow = extra["continuation"]
    body(
        p,
        94,
        "Two large losses for Race prompted this <b>post hoc</b> check. At 192 updates, seeds "
        "701 and 713 trailed their Preselect pairs by 26.01 and 16.78 points. Race exhausted the "
        "20-token limit without a stop on 26.99% and 17.36% of those seeds’ samples. "
        "We kept both seeds. How much of the full gap involves unfinished answers?",
        limit=160,
    )
    rows = []
    for r in breaks:
        rows.append(
            [
                "192 steps" if r["budget"] == "steps" else "Token cap",
                TITLES[r["arm"]] + " − " + TITLES[r["reference"]],
                signed(r["mean"]),
                signed(r["capped"]),
                signed(r["other"]),
                signed(r["median"]),
                f"{signed(r['leave_one_min'])} to {signed(r['leave_one_max'])}",
            ]
        )
    table(
        p,
        169,
        ["Budget", "Difference", "Mean", "Limit", "Other", "Median", "Omit one seed"],
        rows,
        [64, 116, 50, 50, 48, 60, 128],
        left=2,
        lines=(3,),
        height=18.5,
        size=8.6,
    )
    note(
        p,
        311,
        "<b>Table 11.</b> All values are percentage points on the primary panel. A win counts +1, a loss "
        "−1. Limit sums the signed disagreements in which the incorrect answer ran out of tokens. "
        "Other sums the rest. Divide both by all 791,120 paired samples. They add to the mean before "
        "rounding. Pairing depends on the common random draws. The final column gives the range of "
        "20 means, each omitting a different seed. This range measures sensitivity to individual seeds.",
        limit=387,
    )
    subhead(p, 406, "Continue each draw from exactly the same prefix")
    body(
        p,
        418,
        f"We used the three batches chosen earlier for reproduction. Of 200 questions, {follow['main']} "
        "belong to SQuAD. We reran 121 settings and matched the saved first 20 actions or earlier "
        "stops on all 121,000 responses. We allowed up to 20 further actions on unfinished draws. "
        "Only the sampled SQuAD answers enter the table.",
        limit=485,
    )
    rows = []
    for stop in STOPS:
        for arm in ("base", *RULES) if stop == "steps" else RULES:
            key = "base" if arm == "base" else f"{arm}-{stop}"
            rec = follow["sampled"][key]
            rows.append(
                [
                    "Frozen" if arm == "base" else END[stop],
                    "T = 1" if arm == "base" else TITLES[arm],
                    f"{rec['samples']:,}",
                    f"{rec['capped20']:,}",
                    f"{rec['recovered']:,}",
                    f"{rec['capped40']:,}",
                    pct(rec["em20"]),
                    pct(rec["em40"]),
                ]
            )
    table(
        p,
        493,
        ["Budget", "Rule", "Draws", "At 20", "New hits", "At 40", "EM 20", "EM 40"],
        rows,
        [76, 69, 64, 55, 60, 57, 67, 68],
        height=17.8,
        head=7.8,
        size=8.3,
        left=2,
        lines=(1, 4),
    )
    g = follow["gaps"]["steps"]
    note(
        p,
        652,
        "<b>Table 12.</b> At 20 and At 40 count unfinished answers. New hits count those that became "
        "strict matches. EM gives the two exact match rates. On this subset the Race minus Preselect "
        f"gap at 192 updates went from {signed(g['em20'])} to {signed(g['em40'])} points. The batches "
        "cover short, medium and long inputs by design. This small check leaves the training reward "
        "fixed and cannot estimate an effect across the full panel. See docs/qa-tail.md.",
        limit=735,
    )


def build(path: Path):
    q = read(DATA / "qa/summary.json")
    live = read(DATA / "qa/stream-check/summary.json")
    fonts()
    c = Canvas(str(path), pagesize=SIZE, invariant=True, pageCompression=1)
    c.setTitle("Hedged Rollouts | When the fastest answers train the model")
    c.setAuthor("Hedged Rollouts contributors")
    c.setSubject(
        "Online reinforcement learning, rollout scheduling and actual cancellation in passage QA"
    )
    pages = (
        ("Abstract", overview),
        ("Methods", design_page),
        ("Primary estimates", estimates_page),
        ("Selection", selection_page),
        ("Decoding", decoding_page),
        ("Question mix", transfer_page),
        ("Live implementation", stream_page),
        ("Order sensitivity", order_page),
        ("Reproduction", details_page),
        ("Appendix   /   Cost", cost_page),
        ("Appendix   /   Length limit", limit_page),
    )
    check(len(pages) == PAGES, "Page count changed")
    for i, (name, draw) in enumerate(pages, start=1):
        p = dated(c, name, i)
        draw(p, q, live)
        c.showPage()
    c.save()


if __name__ == "__main__":
    build(PAPER / "qa.pdf")
