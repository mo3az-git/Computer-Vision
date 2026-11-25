# 04 · Bird species recognition and anchor matching

**Start with `training/train_bird_fewshot.py`.** Prepare labeled support and query images, train one run on detected crops and another on segmented RGB birds, and compare the two on the same validation queries.

## Files you write

| Path | What goes in this file | Who uses it |
| --- | --- | --- |
| `training/train_bird_fewshot.py` | Start here. Prepare labeled support and query images, train one run on detected crops and another on segmented RGB birds, and compare the two on the same validation queries. | Output two model checkpoints and the settings consumed by member 6. |
| `src/bird_recognition.py` | Implement `recognize_bird(view_rgb, route)` for a species prediction and `match_anchor(anchor_rgb, candidates)` for the best candidate or `No match`. Load the right checkpoint, support data and threshold; apply the same preprocessing to anchors and candidates. | Member 6 calls the first function from the integrated exam and the second from the unseen-bird exam. |

## Files you read

Read bird labels from `CVDatasetFall26/dataset_manifest.csv`, `splits/images.csv` and `splits/bird_species.csv`. Import `detect_bird` from member 3 and `segment_animal` from member 2. Begin with the species split and support/query loader while waiting for their checkpoints. Keep support and query images separate and reserve unseen rehearsal species from recognizer training.

## Files your code produces

| Path | Contents |
| --- | --- |
| `checkpoints/bird_crop/` | Save the crop-route model, its labels and the labeled support data required to predict a species. |
| `checkpoints/bird_masked/` | Save the segmented-route model and its corresponding labels and support data. |
| `checkpoints/bird_recognition/policy.json` | Record `selected_route` (`crop` or `segmented`), both validation accuracies and the calibrated `no_match_threshold`. Keep the selection fixed during the exam. Document a fixed tie choice if validation accuracies tie. |

## Your report evidence

Write your English results section in `reports/bird_recognition/section.md` for member 6. Store the evidence in `reports/bird_recognition/crop/` and `reports/bird_recognition/segmented/`. For each run, use `training.png` for a screenshot of actual training, `metrics.csv` for training and validation measurements, `timing.csv` for training and testing times, and `validation_examples.png` for labeled examples. Include extra screenshots when one image does not cover the evidence.

## Handoff

Send member 6 the two prediction functions, both checkpoint folders and `policy.json`. Member 4 selects the route from validation and owns the similarity and rejection logic. Member 6 reads the selection and writes the exam files.

## Ready for the team when

Report training and validation recognition accuracy for both routes on the same split. Demonstrate an anchor with a correct match and an anchor without a matching candidate. Preserve evidence for both runs.

[Back to the team plan](../README.md)
