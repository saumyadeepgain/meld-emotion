# Emotion recognition in dialogue

**How often can a model give a reliable answer if it can defer uncertain cases?** This study compares seven-way emotion classification on MELD with a confidence cutoff that sends ambiguous utterances for review.

[Recorded test results](outputs/test_results.json) · [Threshold sweep](outputs/confidence_gated_config.json) · [Training script](scripts/train_fast_meld.py) · [Calibration](scripts/optimize_confidence_gating.py)

## Accuracy and coverage

The saved RoBERTa baseline classified **63.83% of 2,610 utterances** correctly. Weighted F1 was 0.632 and macro F1 was 0.469. The lower macro F1 makes the [class-level confusion matrix](outputs/confusion_matrix.png) particularly useful.

| Confidence cutoff | Accepted | Coverage | Accuracy on accepted cases |
| --- | ---: | ---: | ---: |
| None | 2,610 | 100% | 63.83% |
| 0.50 | 1,782 | 68.28% | 73.96% |
| 0.80 | 595 | 22.80% | 88.40% |
| 0.90 | 205 | 7.85% | 90.73% |
| 0.94 | 64 | 2.45% | 95.31% |

At the highest cutoff, **61 of 64 accepted predictions** were correct. The model deferred the other 2,546 utterances. This historical sweep used test labels to explore cutoffs, so these rows are descriptive. They cannot establish future accuracy at a selected threshold.

![Historical accuracy and error rate as the share of accepted examples changes](outputs/confidence_gating_pareto_curve.png)

## How to reproduce the text experiment

Use Python 3.11 and a fresh virtual environment. Obtain the [MELD data](https://github.com/declare-lab/MELD) and place `train_sent_emo.csv`, `dev_sent_emo.csv` and `test_sent_emo.csv` in `data/MELD.Raw/`. The text experiment needs these label files and the pretrained RoBERTa weights. A fine-tuned checkpoint is not included.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_selective
python scripts/train_fast_meld.py
python scripts/optimize_confidence_gating.py
```

Training writes `checkpoints/best_model.pt`. The revised calibration script fits temperature and chooses thresholds on the development split. For each accuracy target it selects the highest coverage among eligible cutoffs with at least ten accepted examples. If none qualify, it records a missing result. It reports test performance only at those fixed cutoffs in `outputs/calibration_results.json`.

The [inference wrapper](models/confidence_gated_classifier.py) requires trained weights. A confidence cutoff determines which predictions to review. Confidence and observed accuracy are separate quantities.


**Checkpoint safety:** these scripts and the inference wrapper load PyTorch checkpoints with `weights_only=False` in the existing native checkpoint-loading path. Such files can execute code when deserialized. Use only checkpoints you generated locally in a trusted environment and control; do not use downloaded, user-uploaded or otherwise unverified checkpoint files. Do not expose this loader to public checkpoint upload or inference services.

## Related experiments

| Question | Implementation |
| --- | --- |
| Does dialogue history help? | [Context-aware model](models/context_multitask_model.py) |
| Can text, audio and video be combined? | [Fusion architecture](models/fusion_model.py) |
| How is an accepted prediction scored? | [Selective metrics](scripts/selective_metrics.py) |
| Which labels get confused? | [Detailed analysis](outputs/detailed_accuracy_analysis.json) |

The scores above refer to the recorded text experiment. The multimodal architecture is a separate path. Labels describe annotated dialogue and give limited information about a person’s actual emotional state.

## Offline visual evaluation evidence

[Open the static evidence companion](docs/evaluation-evidence.html) locally in a browser. It presents the recorded exploratory test-label accuracy/coverage sweep and explicitly separates it from future calibrated performance. No utterances, model weights or user input are included. `python -m unittest -v test_selective_contract` runs the additional synthetic parameter and class-index contract tests without a model checkpoint.
