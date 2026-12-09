# Which recordings contain an alarm?

![Spectrogram of synthetic recording 41. The strongest tone is at 200 Hz in the first second and at 800 Hz in the second.](illustrations/label-prediction-recording.png)

A tag saying “alarm” tells you which recording to open. It still leaves you scrubbing through the audio to find the sound. If you have a few clips someone has already tagged, you can use them to suggest a tag for each new window. In the recording above, you could jump straight to the second window.

`GoldLabelPredictor` takes embeddings of unlabeled windows and stores a score for each tag. Its k-nearest-neighbor tool compares each window with reviewed examples. With three neighbors, a score of ⅔ means that two of them carried that tag. A neighbor tagged with both *hum* and *alarm* votes for both.

## Give the predictor examples you trust

Save the three Python blocks in order as `alarm_review.py` in the repository root and run `uv run python alarm_review.py`. We'll synthesize one-second clips from two tones, a 200 Hz hum and an 800 Hz alarm, and use their Fourier amplitudes as a deliberately simple two-dimensional embedding. The figure above comes from those same waveforms. In real audio, a motor and an alarm can share frequencies. Use the same audio encoder, window length and preprocessing for your reviewed clips and incoming recordings.

```python
from uuid import uuid4

import torch

from goldener import GoldKnnLabelPredictionTool, GoldLabelPredictor

sample_rate = 4000
time = torch.arange(sample_rate) / sample_rate
classes = ["hum", "alarm"]


def waveform(hum, alarm):
    return (
        hum * torch.sin(2 * torch.pi * 200 * time)
        + alarm * torch.sin(2 * torch.pi * 800 * time)
    )


def embed(clip):
    # With a one-second window, FFT bin numbers are frequencies in Hz.
    return torch.fft.rfft(clip).abs()[[200, 800]] * (2 / len(clip))


reviewed = [
    ((1.00, 0.02), [1, 0]),
    ((0.90, 0.09), [1, 0]),
    ((0.85, 0.22), [1, 0]),
    ((0.80, 0.58), [1, 1]),
    ((0.18, 0.88), [0, 1]),
    ((0.08, 0.90), [0, 1]),
    ((0.02, 0.80), [0, 1]),
]
reference = torch.stack([embed(waveform(*levels)) for levels, _ in reviewed])
targets = torch.tensor([tags for _, tags in reviewed])
tool = GoldKnnLabelPredictionTool(k=3)
tool.fit(reference, targets)
```

Each row of `reference` is one reviewed window. The matching row of `targets` marks every tag the reviewer assigned, in `classes` order. In this synthetic reference, a tone earns a tag at amplitude 0.5 or above, so the fourth example carries both tags. Fitting copies the reference vectors and tags into memory. The default cosine distance compares their directions, so turning up both tones by the same factor leaves the balance between them unchanged. Choose a positive `k` no larger than the reference bank.

## Find the window worth listening to

Recording 41 has two windows. Recordings 52 and 63 each have one. Give every window its own `idx_vector`, and give windows from the same recording the same `idx`. The incoming rows contain only IDs and vectors.

```python
# Recording ID, window ID, amplitudes used to synthesize the clip
windows = [
    (41, 410, (1.00, 0.06)),
    (41, 411, (0.04, 0.90)),
    (52, 520, (0.65, 0.65)),
    (63, 630, (0.92, 0.10)),
]
rows = [
    {"idx": recording, "idx_vector": window, "vectorized": embed(waveform(*levels))}
    for recording, window, levels in windows
]
predictor = GoldLabelPredictor(
    table_path=f"alarm_review_{uuid4().hex}", predictor=tool, batch_size=4
)
table = predictor.predict_in_table(rows)
by_window = predictor.get_label_predictions(table)
for window, scores in sorted(by_window.items()):
    print(window, [round(score, 2) for score in scores.tolist()])
```

| Window | Hum | Alarm |
| --- | ---: | ---: |
| 410 | 1 | 0 |
| 411 | 0 | 1 |
| 520 | ⅔ | ⅔ |
| 630 | 1 | 0 |

All three neighbors of window 411 carry the alarm tag. Window 520 lands between the two sounds. Its neighbors include a hum example, an alarm example and the example tagged with both. Each tag gets two votes out of three. Taking only the highest-scoring label would throw away a plausible second tag.

![The seven reviewed embeddings plotted by their relative tone strengths. The three closest directions to window 520 belong to a hum, a hum with an alarm, and an alarm. Each tag receives two of the three votes.](figures/label-prediction-neighbors.png)

## Put recordings in the review queue

To ask “does an alarm occur *anywhere* in this recording?”, retrieve the alarm column by sample ID. The default aggregation takes each tag's highest score across the recording's windows. The code also looks up the window that supplied the alarm score so the reviewer can jump to it.

```python
alarm = classes.index("alarm")
queue = predictor.get_label_predictions(
    table, idx_key="idx", target_position=alarm, threshold=0.5, k=2
)
for recording, score in queue.items():
    candidates = [window for sample, window, _ in windows if sample == recording]
    strongest = max(candidates, key=lambda window: by_window[window][alarm].item())
    print(recording, strongest, round(score.item(), 2))
# 41 411 1.0
# 52 520 0.67
```

Start one second into recording 41, at window 411. Next, check whether both sounds in window 520 merit tags. Recording 63 stays out of this queue because its alarm score is zero. Here `threshold=0.5` means strictly more than half the neighbors voted for the alarm, and the retrieval `k=2` limits the queue to two recordings. The tool's `k=3` still controls the vote.

Recording 41 has sample-level scores of `[1, 1]` because different windows supplied the strongest votes. Use the window scores when you need the timing of an event or evidence that two sounds occurred together.

## Take it to your own recordings

Replace the two-tone vectors with embeddings from your audio pipeline and keep the class names in the order used to build your targets. Keep the file and start time for each window ID so reviewers can find it. A vectorized Pixeltable table with `idx` and unique `idx_vector` columns can go straight into `predict_in_table`. Set `vectorized_key` to your embedding column if it differs from `"vectorized"`. Use `predict_in_dataset` when you want to iterate over the per-vector results as a PyTorch dataset.

Keep a separate set of fully reviewed recordings to choose a vote threshold. Check how many suggested alarms a reviewer confirms and how many known alarms fall below it. Split by whole recording so that adjacent windows from the same event stay together. Even unanimous neighbors can agree on the wrong tag when an unfamiliar sound resembles the reference examples.

The example gives each run a fresh table name. For a real delivery, keep a stable table path and window IDs so a restarted run can reuse completed predictions. Refit the same tool with the same reference rows and class order on restart. Once reviewers correct the tags or you change the encoder or voting settings, use a new result table. If you need reviewed examples to start with, embedding-based selection can help you choose a varied first batch. [Choosing what to label with embedding-based selection](GOLD_SELECTION.md)
