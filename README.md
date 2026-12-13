# NS-CogMem

NS-CogMem traces a learner’s knowledge across exercises and tutoring sessions. It keeps a compact memory for each learner and calls a language model when a prediction is uncertain or the learner needs a hint.

## Overview

<p align="center">
  <img src="./figs/architecture.png" width="70%" alt="Semantic anchors, learner memory and cognitive prefix bridge">
</p>

A multilingual encoder maps exercises and knowledge components (KCs) to a shared key space. The tracer predicts correctness from the learner’s decayed memory before receiving the answer. After grading, a curriculum-weighted ridge projector constrains changes to both the gradient and momentum. With the default dimensions, each learner stores two 64 × 128 FP16 matrices, eight practice counts and eight timestamps, totaling 32,832 bytes. The frozen language model receives eight learned prefix tokens derived from the pre-update state.

---

## Requirements

- Linux, Python 3.10 or 3.11, and an NVIDIA GPU. The target configuration is an A100 80 GB, PyTorch 2.4.1 and CUDA 12.1.
- Sentence Transformers 3.2.1 for multilingual MPNet embeddings and PEFT 0.13.2 for Qwen2.5-7B-Instruct adapters. Both source trees are pinned under `third_party/`.
- Qwen2.5-72B-Instruct on a separate inference endpoint for generating alignment dialogues. The fast tracer trains independently.
- User-provided structured datasets and disk space for features, checkpoints and outputs. MathDial annotations and base model weights are retrieved on first use.

---

## Usage

### 1. Install NS-CogMem

```bash
git clone --recurse-submodules https://github.com/QSI432/NS-CogMem.git
cd NS-CogMem
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

For an existing clone, run `git submodule update --init --recursive`. The source ZIP includes both submodules. A container build is also available with `docker build -t nscogmem .`.

### 2. Prepare Learner Streams

MathDial is the shortest path from public data to a trained checkpoint. The importer preserves the released training and test partitions. A fixed seed reserves validation dialogues within training. The importer skips turns without a binary label or a skill annotation. Check `*.counts.json` for retained streams, events and scored events in each split.

```bash
python prepare.py --output data/mathdial.jsonl dialogue
python bundle.py --events data/mathdial.jsonl --out data/mathdial.pt
```

For structured tracing, pass the corresponding release files to the importer. Use question-level XES sequences and the non-scaffold ASSIST2009 skill-builder file. For Junyi, `topics.txt` contains the selected topic names, one per line.

```bash
python prepare.py --output data/xes.jsonl xes --logs data/xes/train_valid_sequences_quelevel.csv data/xes/test_quelevel.csv --catalog data/xes/questions.json --kc-routes data/xes/kc_routes_map.json
python prepare.py --output data/eedi.jsonl eedi --logs data/eedi/train_task_3_4.csv --answers data/eedi/answer_metadata_task_3_4.csv --catalog data/eedi/question_metadata_task_3_4.csv --subjects data/eedi/subject_metadata.csv --graph-out data/eedi-tree.csv
python prepare.py --output data/junyi.jsonl junyi --logs data/junyi/logs.csv --catalog data/junyi/exercises.csv --topics data/junyi/topics.txt
python prepare.py --output data/assist.jsonl assist --logs data/assist/skill_builder.csv
python bundle.py --events data/eedi.jsonl --edges data/eedi-tree.csv --fold 0 --out data/eedi-0.pt
```

Use `--fold 0` through `--fold 4` to partition structured logs by learner. Each bundle writes its assignment to `*.splits.json`. To select a known split, supply `--manifest` with a JSON object mapping each learner ID to `train`, `valid` or `test`. A supplied curriculum is a CSV with `source,target,weight` and exact KC names. Without one, the builder estimates the graph on the training fold. [XES3G5M](https://github.com/ai4ed/XES3G5M) · [MathDial annotations](https://github.com/umass-ml4ed/dialogue-kt)

### 3. Train and Evaluate the Fast Tracer

```bash
python run.py train --bundle data/mathdial.pt --out runs/fast --seed 0 --chunk 1
python run.py evaluate --bundle data/mathdial.pt --checkpoint runs/fast/best.pt --out results/fast
python run.py train --bundle data/eedi-0.pt --out runs/eedi-0
python run.py evaluate --bundle data/eedi-0.pt --checkpoint runs/eedi-0/best.pt --out results/eedi-0
```

Training uses 50 epochs, AdamW and 512-turn truncated backpropagation. Dialogue updates default to one turn so that the next prediction uses the previous reply. Structured logs default to chunks of up to 16 turns. Evaluation updates the memory after each observed answer. For questions submitted together, it scores the entire group before observing any of its answers. The evaluator writes predictions, AUC, accuracy, Brier score, negative log-likelihood and 15-bin expected calibration error. Resume an interrupted training run at its last completed epoch with `--resume`.

To evaluate later arrivals and long histories, prepare a separate bundle for each protocol. The Junyi command reads absolute presentation times from newly imported logs. It sets global 70/10/20 cutoffs, keeps timestamp ties together, and replays each learner's earlier answers before scoring the target interval. Unseen items use a shared zero offset. EdNet-KT1 uses an 80/10/10 learner split. All questions in the same solving attempt are scored before any answer is applied. Its long-history cohort starts after 1,000 completed answers.

```bash
python deployment.py --out data/forward.jsonl junyi --events data/junyi.jsonl
python deployment.py --out data/ednet.jsonl ednet --logs data/EdNet-KT1 --catalog data/contents/questions.csv
for dataset in forward ednet; do
  python bundle.py --events "data/$dataset.jsonl" --out "data/$dataset.pt"
  python run.py train --bundle "data/$dataset.pt" --out "runs/$dataset"
  python run.py evaluate --bundle "data/$dataset.pt" --checkpoint "runs/$dataset/best.pt" --out "results/$dataset"
done
```

<p align="center">
  <img src="./figs/retention.png" width="95%" alt="Off-topic drift, time-gap retention and four-parameter response curves">
</p>

Use `audit.py spectrum` for active and distant canonical gains. On Junyi, pass the expert DAG to `audit.py stability --expert` with a tracer trained on the inferred graph to measure interference using an independent definition of related skills. The audit reports raw drift, clock-matched drift and eligible probe counts. A missing AUC means that the eligible targets contain fewer than two outcome classes.

### 4. Align the Tutor and Evaluate Dialogue Predictions

Start an OpenAI-compatible teacher endpoint serving `Qwen/Qwen2.5-72B-Instruct` at revision `495f39366efef23836d0cfae4fbe635880d2be31`. Set `NS_TEACHER_KEY` if the endpoint requires authentication.

```bash
python alignment_data.py --events data/mathdial.jsonl --bundle data/mathdial.pt --out data/alignment.jsonl --url http://localhost:8000/v1
python bridge.py --bundle data/mathdial.pt --checkpoint runs/fast/best.pt --dialogues data/alignment.jsonl --out runs/bridge
python dialogues.py test --bundle data/mathdial.pt --checkpoint runs/fast/best.pt --bridge runs/bridge --out results/mac
python dialogues.py multi --bundle data/mathdial.pt --checkpoint runs/fast/best.pt --bridge runs/bridge --out results/multisession
python dialogues.py resolution --bundle data/mathdial.pt --checkpoint runs/fast/best.pt --bridge runs/bridge --out results/resolution
```

The generator targets 1,500 new verified dialogues and filters against held-out MathDial and MathTutorBench problems. It records the source ID, teacher revision and checks for each accepted dialogue. Alignment freezes the tracer and trains the prefix bridge and rank-16 LoRA adapters. Slow predictions are requested when binary entropy exceeds 0.62 nats and blended equally with the fast prediction.

MultiSession carries state across up to five held-out dialogues in the same semantic unit. Units use training-only centroids and a minimum-distance assignment with capacities in groups of five, allowing one short group. The trajectories are constructed from separate sessions. Add `--multisession` to fast-tracer training to train and validate on within-split trajectories, then align the bridge to that checkpoint.

Resolution scores the pre-final-turn prediction on a seeded sample of 105 independent resolutions and 105 unresolved or revealed outcomes. Both modes export the selected IDs to `manifest.json`. Pass this file back with `--manifest` to replay the same ordered groups or balanced sample. Use `--prior-only` for a history-reset control.

<p align="center">
  <img src="./figs/routing.png" width="95%" alt="Drift, plasticity and the accuracy versus slow-call trade-off">
</p>

CoMTA is available for internal non-commercial evaluation under its release terms. With an authorized local annotation file, run the following cross-corpus evaluation. The checkpoint is trained on MathDial and external KC names are matched to its semantic anchors. [CoMTA evaluation terms](https://github.com/umass-ml4ed/dialogue-kt/blob/c61f335f89005161b6ef439872cc1735bee26745/data/annotated/COMTA_LICENSE.txt)

```bash
python prepare.py --output data/comta-eval.jsonl dialogue --comta data/local/comta_atc.csv
python dialogues.py comta --events data/comta-eval.jsonl --bundle data/mathdial.pt --checkpoint runs/fast/best.pt --bridge runs/bridge --out results/comta-transfer
```

### 5. Evaluate Tutoring and Batched Serving

```bash
git clone https://github.com/eth-lre/mathtutorbench.git data/mathtutorbench
git -C data/mathtutorbench checkout 6faed173ec2bef55cb899b2a3e0f93982f9cb176
python tutoring.py scaffolding_generation_hard --benchmark data/mathtutorbench --history data/mathdial.jsonl --bundle data/mathdial.pt --checkpoint runs/fast/best.pt --bridge runs/bridge --out results
python data/mathtutorbench/reward_model/compute_scaffolding_score.py --data_path results/generations-NSCogMem-scaffolding_generation_hard.json
python tutoring.py math500 --bundle data/mathdial.pt --checkpoint runs/fast/best.pt --bridge runs/bridge --out results
```

The benchmark adapter also accepts `student_solution_correctness`, `mistake_location`, `mistake_correction`, `scaffolding_generation` and `pedagogy_following_hard`. It uses the upstream prompt and response parser for each task. Scaffolding’s built-in `match` measures question form. The separate reward evaluator scores the generated utterances. History-conditioned tasks record the count of matched prior graded utterances. MATH-500 begins each problem at the prior and uses symbolic answer verification.

To batch routed turns, stage the cognitive prefix and templated token embeddings in the training environment. Run decoding in a separate environment containing `vllm==0.10.2` and its matching PyTorch and CUDA runtime.

```bash
python serve_queue.py stage --bundle data/mathdial.pt --checkpoint runs/fast/best.pt --bridge runs/bridge --out runs/queue
# In the vLLM environment
python serve_queue.py decode --queue runs/queue --out results/batched.jsonl
```

`--action hint` stages post-reply hints on incorrect graded turns. The default `mac` path stages correctness predictions before grading. Fast-tracer timing is available with `audit.py timing`. It reports synchronized batch-one update latency and the persistent learner-state byte count separately from shared model memory.

<p align="center">
  <img src="./figs/scaling.png" width="95%" alt="Learner-state capacity, prediction throughput and history-length scaling">
</p>

### 6. Run Controlled Comparisons

Train a separate checkpoint for each configuration. The bundle accepts `--id-only`, `--train-noise`, `--edge-dropout` and `--groups`. Training accepts `--ridge`, `--dk`, `--chunk`, `--projection` and individual switches for the response head, decay and diagnostic loss. For unseen XES stems, build with `--unseen-fraction 0.15` and evaluate with `--cold-only`.

```bash
python simulate.py generate --transfer --seed 0 --out data/bkt-transfer
python bundle.py --events data/bkt-transfer/events.jsonl --edges data/bkt-transfer/edges.csv --manifest data/bkt-transfer/splits.json --out data/bkt-transfer.pt
python run.py train --bundle data/bkt-transfer.pt --out runs/bkt-transfer
python simulate.py evaluate --bundle data/bkt-transfer.pt --checkpoint runs/bkt-transfer/best.pt --latents data/bkt-transfer/test-latents.npz --out results/mastery.json
```

The simulator produces six four-skill chains, held-out latent trajectories and an exact chain-filter oracle. Omit `--transfer` to disable parent-to-child learning. Generate the events and latents together. Evaluation checks the practice schedule and responses for every learner. A successor enters the transfer cohort after its parent is practised and leaves when it is practised directly.

<p align="center">
  <img src="./figs/robustness.png" width="95%" alt="Response noise, graph perturbation and key-width sensitivity">
</p>

For paired comparisons, supply `compare.py --spec comparisons.json --out results/paired.json` with one entry per dataset. The example below compares two runs on the same held-out dialogues. Each system lists one prediction file per seed or fold. Use equal stratum IDs for seeds with the same held-out learners and distinct IDs for independent folds. The script pairs events by learner, session and turn, resamples whole learners or trajectories 10,000 times and applies Holm correction across all supplied comparisons.

```json
{
  "MathDial": {
    "reference": "MAC",
    "strata": [0],
    "systems": {
      "MAC": ["results/mac/predictions.jsonl"],
      "fast": ["results/dialogue-fast/predictions.jsonl"]
    }
  }
}
```

Generate `results/dialogue-fast` using `dialogues.py test` with the same fast checkpoint and without `--bridge`.

---

## Reference

1. [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)
2. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
3. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)
4. [MathDial: A Dialogue Tutoring Dataset with Rich Pedagogical Properties Grounded in Math Reasoning Problems](https://aclanthology.org/2023.findings-emnlp.372/)
5. [Exploring Knowledge Tracing in Tutor-Student Dialogues Using LLMs](https://arxiv.org/abs/2409.16490)
6. [MathTutorBench: A Benchmark for Measuring Open-Ended Pedagogical Capabilities of LLM Tutors](https://arxiv.org/abs/2502.18940)
