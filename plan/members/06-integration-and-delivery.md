# 06 · Exam scripts, integration and final report

**Start with `scripts/test_integrated.py`.** Import `predict_parent`, `segment_animal`, `detect_bird`, `recognize_bird`, and `predict_breed`. Run both recognition routes for a bird, or the segmented breed route for a pet.

## Files you write

| Path | What goes in this file | Who uses it |
| --- | --- | --- |
| `scripts/test_integrated.py` | Start here with input reading and output writing. Import `predict_parent`, `segment_animal`, `detect_bird`, `recognize_bird`, and `predict_breed`. Run both recognition routes for a bird, or the segmented breed route for a pet. | Produces one text file and mask per input, a box visualization for birds and a CSV covering all bird inputs. |
| `scripts/test_unseen_birds.py` | Read one anchor and N candidate images. Pass them to member 4’s `match_anchor` and report the matched candidate or `No match`. | This is the independent unseen-species exam entry point. |
| `README.md` | Write the repository-level setup guide, checkpoint locations, and exact commands for both exams. | The team and examiner run the project from these instructions. The dataset guide is `CVDatasetFall26/README.md`. |
| `requirements.txt` | Collect the Python dependencies actually used by members 1–5 and test that the documented environment can run the two scripts. | The team uses this file to reproduce the exam environment. |
| `reports/final_report.pdf` | Assemble the five report sections, screenshots, model timings, metrics and validation examples. Add end-to-end runs and the two exam commands, then export the final PDF. | The report accompanies the full code and practical evidence. |

## Files you read

Read the five `src/` inference modules, model checkpoints, `splits/labels.json`, `checkpoints/bird_recognition/policy.json`, and the five `reports/<task>/section.md` files. Member 6 owns input reading, routing and writing output. Model-specific preprocessing, decisions and bug fixes belong to the corresponding module owner.

## Files your code produces

| Path | Contents |
| --- | --- |
| `results/integrated/<image_id>/prediction.txt` | Line 1 contains the parent class. Line 2 contains the breed or the bird species from member 4’s fixed validation-selected route. |
| `results/integrated/<image_id>/mask.png` | Save the predicted segmentation mask for every input image. |
| `results/integrated/<image_id>/detection.jpg` | Save the predicted bounding box visualization for bird inputs. |
| `results/integrated/bird_predictions.csv` | Write one row per bird, including agreements. Proposed fields are `image_id`, `crop_prediction`, `segmented_prediction`, and `selected_route`. |

## Integration implementation checklist

- Load all five inference modules using their public functions; avoid retraining when imported. Use a single RGB uint8 NumPy input convention, original image coordinates, and CPU-compatible checkpoints. Device selection should be configurable; do not require DirectML on another teammate's machine.
- Use the shared test split for a labeled end-to-end rehearsal after freezing model and route selection. Keep test inputs untouched by model training. Report end-to-end parent and subclass correctness as well as per-stage metrics.
- Validate interface shapes and no-detection/empty-foreground behavior with members 2–5. Save lossless ID masks (0–3) and a colorized visualization separately if needed. Record unsuccessful stages explicitly; never silently drop an input. Keep the fixed bird route even when the other route would have been correct; any fallback must be agreed and documented before test and must not obscure failures.
- Preserve original input IDs, stable per-image output paths and one row per bird; include detection status and foreground status as extra CSV fields if helpful. Map the anchor function's zero-based candidate index to the original filename; preserve `No match`.
- Collect exact environment and version information from each owner; document CPU/CUDA/DirectML installation alternatives rather than forcing incompatible torch packages together. Run both scripts from a clean process using only supplied checkpoints and reference data.
- Gather actual screenshots, curves, metrics, timing, examples and independent test results from each owner. See [shared protocol](../training-protocol.md).

## Handoff

Before checkpoints arrive, test folder reading and file naming on sample inputs. For the final rehearsal, use the actual saved checkpoints. Return model-specific failures to the member who owns the relevant `src/` file.

## Ready for the team when

In a fresh process, run a bird, cat and dog through the integrated script. Check that each bird’s second line matches the selected column in the CSV. Run the unseen-bird script with one match and one no-match case. Deliver both scripts, all required files and the combined report.

[Back to the team plan](../README.md)
