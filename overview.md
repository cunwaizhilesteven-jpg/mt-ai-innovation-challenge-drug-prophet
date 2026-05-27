Overview
You will forecast the final stable penicillin concentration from early-window time-series observations in industrial fermentation batches.

Start

11 days ago
Close

a month to go
Description
Welcome to the Mettler Toledo Industrial AI Challenge: Penicillin Concentration Prediction. This competition is designed to help participants work with a realistic industrial fermentation forecasting problem and to evaluate methods that can translate early process observations into reliable late-stage quality estimates.

This competition asks participants to estimate the final stable penicillin concentration of an industrial fed-batch fermentation batch from the early portion of that batch only.

The benchmark is built on an industrial-scale penicillin fermentation simulator originally described by Goldrick et al. (2015). It models a 100,000 L fermenter operated with Penicillium chrysogenum and captures the main process dynamics that matter in practice, including biomass growth, penicillin synthesis, oxygen transfer, viscosity change, pH control, dissolved-gas behavior, nutrient limitation, and typical process disturbances.

IndPensim

In a fed-batch process, the reactor is not filled once and left unchanged. Feed streams, air, acid/base, antifoam, and other control actions are adjusted throughout the batch. As a result, the final product quality is determined by both the current process state and the control trajectory taken during the run. Early observations therefore contain predictive signal, but they are incomplete and noisy.

The task is designed as an early-window regression problem. For each released sample, participants observe only the beginning of the batch together with the available process variables, batch-level control strategy metadata, and PCA-compressed Raman features. The objective is to predict the final stable penicillin concentration at the end of the batch.

This setting is intentionally practical. In production, a reliable early estimate can answer questions such as:

Is the batch likely to finish below the target range?
Should the feeding or control strategy be adjusted earlier?
Is the batch following a normal trajectory or drifting toward an abnormal regime?
Which batches should receive priority attention before completion?
In other words, the competition is a soft-sensor benchmark: it evaluates whether early process measurements are sufficient to infer a later quality outcome. The value of such a model lies in decision support, because the true quality variable is usually delayed, expensive, or unavailable online.

To make the benchmark informative, the difficulty is controlled through the observation window and the quality of the released sample rather than through a different target definition. Public samples are generally easier and use longer windows, while private samples emphasize shorter windows, stronger missingness, and heavier perturbations. A competitive method should therefore learn the underlying process structure, not just memorize a narrow pattern.

The practical question behind the benchmark is simple: given only the early part of a complex industrial penicillin batch, can you estimate the final stable concentration accurately enough to support real operational decisions?

Please click the link to sign up for the competition: https://umu.cn/course/?groupId=7276467&sKey=7acb

Evaluation
Evaluation Metric
The official metric is MAE, with a range of [0, ∞), where 0 indicates perfect prediction.


N: Number of evaluated samples.
Pred: Predicted target_stable_mean for sample $i$.
True: Ground-truth target_stable_mean for sample $i$.
Interpretation: Lower MAE indicates better performance.
Submission File
For each sample_id in the test set, you must predict the target_stable_mean. The file should contain a header and have the following format:

sample_id,target_stable_mean
batch_11_5,12.5
batch_12_10,10.8
...
Evaluation & Weights
The final ranking is determined by a weighted combination of the Private Leaderboard (60%) and a Technical Review (40%). Public scores are for reference only. Participants seeking a final ranking must submit a complete, reproducible solution package, including final models, inference scripts, and full documentation.

Public Leaderboard (0%): Provided for mid-competition feedback only and does not contribute to the final score.
Private Leaderboard (60%): Determines the main final score on the higher-difficulty visible evaluation subset.
Technical Review (40%):
Reproducibility & Completeness (15%): Whether data preparation, training, inference, and submission steps are fully documented and can be reproduced end-to-end.
Methodological Soundness (10%): Whether modeling choices are reasonable, technically justified, and consistent with the competition setting.
Engineering Usability (10%): Inference speed, runtime stability, and ease of execution/deployment in a practical workflow.
Technical Communication Quality (5%): Clarity, structure, and professionalism of the report, code organization, and supporting materials.
Compliance & Notes
Fair use: Only compliant data and dependencies are allowed; any forged submission or rule-violating behavior will invalidate the result.
No Internet Access: The inference process must be self-contained; accessing external APIs or servers is strictly prohibited.
Audit: For abnormal leaderboard patterns, the committee may request code, logs, and reproducibility evidence.
Difficulty reminder: The private leaderboard is intentionally harder and contains more early windows, corruption, and distribution shifts.
Evaluation Mechanism: The technical review may be assisted by Large Language Models (LLM) to ensure objective, efficient, and fair evaluation of the technical materials.

Timeline
Stages	Periods	Comments
Round 1: Kaggle Submission	April 30 - June 30, 2026	Participants submit predictions on Kaggle. The top 20 teams/individuals based on the leaderboard advance to the final round.
Round 2 Preparation: Finalist Presentation Prep	July 1 - July 14, 2026	Finalists prepare a PPT covering methodology, model design, robustness strategy, and explainability analysis.
Final Round: Online Presentation and Evaluation	July 15, 2026	The top 20 teams/individuals present to the judging panel. Final ranking is based on private leaderboard and technical review.
Results Announcement	July 20, 2026	Official release of final rankings and award recipients.
Licenses & Originality
License & Commercial Usage
Permitted (commercially free/permissive): Apache 2.0, MIT, BSD 2-Clause, BSD 3-Clause, ISC, or equivalent licenses allowing free commercial use.
Not permitted: GPL, GPLv2, GPLv3, AGPL, and other strong copyleft licenses, unless explicitly approved by the committee.
Third-party components: All dependencies must be legally usable for competition submission and potential industrial deployment.
Originality, Disclosure & Open-source Obligation
Teams must own rights to their core logic or fully comply with third-party license terms.
Submissions must include a dependency list and a reproducible execution path.
Winning teams may be required to open-source core code, inference pipeline, and essential reproducibility instructions within the committee-defined timeframe.
Commercially sensitive information or restricted data may be redacted where allowed by the rules.
A Software Composition Analysis (SCA) review may be conducted during technical evaluation.
Citation
Dai Feng, Yu Jingquan, Zhang Yanqian, Shan Shu, Cao Conghan, Zhuang Xiaoming, Ma Yangle, Wu Xiaoting, Jiang Wenjiao, Xiang Shuhan, Wan Yi. Mettler Toledo Industrial AI Challenge: Drug Prophet. https://kaggle.com/competitions/mt-ai-innovation-challenge-drug-prophet, 2026. Kaggle.