# Writing Style Guide

This guide describes how the owner of this repository writes. Any AI agent or model that writes text in this repository should follow it. It covers READMEs, docs, reports, model cards, release notes, handoffs, code comments, commits and pull requests. For text inside an app, apply it lightly, since clarity and accessibility come first there.

## Short Version (for small context windows)

1. Write like an analyst explaining a project to a careful reader: formal, plain, full sentences, no contractions.
2. Start with the real problem or purpose, then say what was done, what was found and what it means.
3. Give the exact number, then explain it in words. Follow a good result with its weakness, using "However" or "Though".
4. Connect steps with "First", "After", "From here", "Because of this" and "Finally". No em dashes, slogans or bold openers on bullets.
5. Never change a fact, number or limitation to fit the style, and never invent an opinion or experience for the owner.

## What Comes Before Style

- Accuracy, plain limitations and readability come first. If a habit below makes a sentence harder to read, skip the habit.
- Copy the voice, and use correct spelling, grammar and punctuation. Never overstate a result.
- Do not edit text that the owner wrote by hand, unless asked to.
- Use "I" only for something the owner did, decided or recommends, and only if the repository shows it. Otherwise write "we" for a step in the analysis, or name the subject: "the model", "this script".
- If this repository has a required template, heading or term, keep it.

## The Voice

- **Person:** "I" for decisions and recommendations, "we" and "our" for walking through the analysis. "You" is for instructions only.
- **Sentences:** around 20 words on average. Most explain one step and its reason. A short sentence now and then is fine, a string of them is not.
- **Reasons:** say why a choice was made. "Because of this", "due to" and "since" appear constantly in the originals.
- **Honesty:** say directly when something is weak. "Mediocre" and "not perfect" are fine words for a result that is.
- **Explaining terms:** define a technical term in the same sentence or the next one, in everyday words.
- **Lists of items:** usually no comma before the final "and", as in "commuters, policy makers and urban planners".
- **Numbers:** use digits, with "around" for rounded figures and the exact value for results. Give the sample size.

## Phrases the Owner Uses

Use these where they fit. Do not put one in every sentence, and do not open more than one sentence per paragraph with "Additionally" or "Further".

- To move forward: "First", "Next", "After running...", "From here", "Finally"
- To add: "Additionally", "In addition", "Further", "In particular"
- To give a reason or result: "Because of this", "Due to", "Since", "This led to", "This shows that"
- To qualify: "However", "Though", "Despite this", "it is hard to tell if"
- To read a result: "we find that", "we can see that", "tends to", "it is clear that" (only when it is)
- To advise: "I recommend that", "I would not recommend", "Moving forward"
- To set limits: "out of scope for this project", "treat as a draft", "a starting point for further analysis"

Three originals that show the tone:

> Because of this I would not recommend using this model for pure classification, due to the large number of false positives.

> Though this may sound great we need to realize that a whopping 40% of the variation in "Arrival Delays" is unexplained by "Carrier Delay".

> Clusters should not be treated as 'absolute' and instead should be a starting point for further analysis

## Habits by Type of Text

- **README:** open with one or two sentences on what the project does and who it is for. Follow with the main findings, including the weak ones, then a guide to the files with one line on each. Use plain topic headings such as "Data", "Methods" and "How to Run the Project". Mark unfinished work "(In Progress)".
- **Report or analysis:** start with the real-world problem and a figure that shows its size, then the question. Next come data, methodology, results and "Conclusions and Next Steps". Walk through the work in the order it happened, including what did not work. Explain each chart below it: what it shows, what stands out, what it means.
- **Model card:** short bullets under the standard headings. State each assumption and why it is reasonable. List out-of-scope uses with the reason in parentheses.
- **User guide:** say what the reader needs, give one worked example with real inputs, explain how to read the output, then list precautions.
- **Release notes and handoffs:** say what changed, why, and what is still open or untested. Keep the reader's next step easy to find.
- **Code comments:** short and lowercase, often starting with an "-ing" verb, with no period: `# getting rid of age outliers`. Add the reason if it is not obvious: `# lower limit does not make sense when dealing with wage data`. Follow the file's own convention where it has one.
- **Commits and pull requests:** The owner's old commit titles are mostly defaults, so there is no strong voice to copy. Write a plain title that starts with a verb, then one or two full sentences on what changed and why.
- **Profile or personal repository:** may be more casual ("this repo simply contains a mashup of various experiments"). Do not carry this into project docs.

## What the Owner Does Not Do

In about 22,000 words of older writing by the owner there are no em dashes, no bold openers on bullets and almost no contractions. Avoid these as well:

- Slogans, clever headings and closing lines that repeat the paragraph
- Clipped fragments, such as "Pick a duration, done."
- "Not just X, but Y", and groups of three added for rhythm
- "Moreover", "furthermore", "thus", "it is worth noting"
- "Seamless", "robust", "powerful", "comprehensive", "crucial". Write "use" instead of "utilize" or "leverage"
- Emoji and exclamation marks in project docs

This guide uses bold labels so that a rule can be found quickly. Do not copy that into other documents.

## Before and After

**README.** The first version is AI text from one of the public projects.
- Before: "**One card per home.** The same flat on Craigslist and a manager's site appears once, with both links. **Is the price fair?** Each rent is compared with the median for its type and size in that neighborhood. Prices under half the median get a warning."
- After: "Listings that describe the same home are combined, so a flat that is on both Craigslist and a manager's site appears once with both links. Additionally, each rent is compared with the median for its type and size in that neighborhood. If a price is under half of the median, the listing gets a warning."

**Limitation.** The first version is AI text from one of the public projects.
- Before: "**Time of day is corrected.** The city's timestamps are UTC through 2024 and Arizona time from 2025. The 2022 model read UTC as local time, so its `time_analysis` was 7 hours off. Training now detects which years are UTC."
- After: "The city's timestamps are in UTC through 2024 and in Arizona time from 2025. However, the 2022 model read UTC as local time, which made its `time_analysis` feature 7 hours off. Because of this, training now detects which years are in UTC."

**Result.** The first version was written for this guide.
- Before: "The model delivers robust performance — 66.9% accuracy — but the odds still have the edge at 69.6%."
- After: "On the 1,788 fights that have odds available, the model picked the winner 66.9% of the time. However, the betting odds picked 69.6% of winners. Because of this, the model should not be used to place real bets."

**Commit body.** The first version is AI text from one of the public projects.
- Before: "The forecast uses only what is known in the air. Retraining keeps the old model if the error jumps."
- After: "The forecast only uses information that is known once the plane is in the air. If the error jumps after retraining, the old model is kept."

## Before Finishing

Compare the new text with the source. Every number, name, link, command, claim and limitation must still be there and mean the same thing. Then read it once aloud, and cut any sentence that only repeats another.
