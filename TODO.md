# ChordListener — to do

Updated 2026-12-20. Tick items off as they are done; newest decisions go in CLAUDE.md.

## 1. Bringing in the ChatGPT version (next session)

How to hand it over, so nothing gets overwritten:
- [ ] Upload it as a ZIP (or a folder) **next to** this project, not on top of it: e.g. put it in the repo under `incoming/chatgpt/`, or attach the ZIP in the chat. Say which ChordListener version it started from (the ZIP name tells: `epic-pasteur` = current, `tender-sagan` = old).

What I will do with it:
- [ ] List every file that differs from the current branch and sort the changes into: new features, fixes, rewrites of things we already have, and things that would undo recent work.
- [ ] For each change that touches accuracy (notes, chords, beats, tabs): measure it on the same test recordings as now and keep it only if it scores better or equal (numbers in CLAUDE.md under "Accuracy now"). Same for speed.
- [ ] Check new models, data and libraries for their licence (allowed to sell? allowed to train on?) and add credits to THIRD_PARTY_NOTICES.md.
- [ ] Keep the house rules: no AI service called while analysing a song (zero tokens per song), no scraped Ultimate Guitar / YouTube data, SMD piano only for testing, never train on GuitarSet players 04–05.
- [ ] Merge the parts we keep in small steps, with tests for each, so every step can be undone on its own.
- [ ] Run all tests (`python -m pytest -q`), check the website in a browser, bump ENGINE_VERSION if results change, update README/CLAUDE.md, commit and push.
- [ ] Give you a short list: what was taken over, what was left out and why.

## 2. Still to do (from before)

Most useful first:
- [ ] **Real-song chord test**: a handful of your songs where the chords come out wrong, each with the correct chords (chord sheet you trust, or what you play). Line them up with the chord-sheet import and measure every chord change. This is the best way to fix "chords and change times wrong on real songs".
- [ ] **Singing** is the weakest part (~60% of notes right): look for a voice-specific note model with a licence that allows selling.
- [ ] **Full-band songs**: more training material with real band recordings and timed chords (full Slakh2100 is ~100 GB: a job for the PC).
- [ ] **Note filter**: retrain with the guitar model's output as extra input (CPU is enough).
- [ ] **Free-tempo music** (rubato, e.g. classical song): bar lines are right only ~24% of the time.
- [ ] **Guitar model**: train longer on the RTX 3070 (it was still improving when it stopped).
- [ ] **Bends** in guitar tabs: detection not good enough yet (~16–20% right), not switched on.

Website:
- [ ] Nicer piano sound for "play the sheet music" (a sampled piano, e.g. Salamander Grand, CC BY 3.0; makes the page heavier).
- [ ] A cursor in the sheet music that follows the music while it plays.
- [ ] Shared versions and ratings: move from files to a real database before going live.
- [ ] Ads (CL_ADS) when you are ready to switch them on.
