# Notebooks

Run in numeric order. Each assumes Colab with Drive mounted and the AMOT repo
at `/content/drive/MyDrive/AMOT`. See `../REPRODUCE.md` for prerequisites and
`../ENVIRONMENT.md` for versions.

| # | Notebook | Purpose | Time |
|---|---|---|---|
| 01 | `dcnv2_build_test` | Compile DCNv2 and run its correctness suite. Nothing else runs until this passes. Required every fresh runtime. | ~10 min |
| 02 | `amot_dense_baseline` | Dense AMOT reference: **MOTA 44.1 / IDF1 61.5** at 100% detector calls. Also verifies the skip-path harness reproduces dense exactly when forced. | ~20 min |
| 03 | `amot_gflops` | Detector cost: **181.83 GFLOPs/frame**, 20.35M params at 1088×608. Uses a DCN hook because `thop` cannot see deformable convolution and otherwise undercounts by 20%. | ~5 min |
| 04 | `emo_baseline_and_aggregation` | EMO with the last-detected reference frame, plus the min/p10/p25 aggregation study. Writes `emo_frontier.json`, `agg_frontier.json`. | ~3 h |
| 05 | `emo_faithful_baseline` | EMO with its **own** consecutive-frame reference (`prev_img = img0` every frame) at both `k=4` and `k=3`, isolating the reference-frame choice from the cap. Writes `emo_faithful_frontier.json`. | ~2.5 h |
| 06 | `ids_main` | **The method.** IDS sweep across six budgets, risk-term ablation, per-sequence significance testing, headline figures. Writes `ids_frontier.json`. | ~2.5 h |
| 07 | `frontier_analysis` | All comparison plots and matched-accuracy tables from the saved JSONs. CPU only. | ~1 min |

## Why there are two EMO notebooks

Notebook 04 compares the **last-detected** frame against the current one.
Notebook 05 compares **consecutive** frames, which is what EMO's `track.py`
actually does.

The difference is substantive: cropping an old image at a current predicted
box means the crop slides off the object as it moves, so NCC decays from
spatial mismatch on top of genuine appearance drift. Correcting it makes EMO
weaker (IDF1 55.8 vs 58.6 at ~59% budget), so notebook 04's runs are an
unintentionally *stronger* baseline than the published method.

Both are reported. Notebook 05 exists so that "did you run EMO as its authors
specify?" has a documented answer.

## Notes

Notebooks 06 and 07 load helper functions (`load_ann`, `eval_accumulators`,
`overall_metrics`, `parse_amot_results`) by exec'ing cells out of an earlier
pipeline notebook rather than redefining them, so the evaluator is provably
identical across every experiment. The path is set by `SRC_NB` near the top.

Every sweep is resumable: each operating point writes its per-sequence results
and a `.stats.json` sidecar before moving on. An interrupted run resumes where
it stopped, which matters because Colab GPU quotas run out mid-sweep regularly.
