# Presenting RouteForge

## Recruiter version

RouteForge tests whether a system choosing between language models should change its behavior. Customers often rate only some answers. In one controlled example a worse model appeared much better because most failures went unreported. The project shows how to measure that bias, when to seek more evidence and how to keep a local inference service running when the first model fails.

**CV description.** Local LLM routing research project combining contextual policies, selective-feedback experiments and a FastAPI/SQLite inference service. Includes reproducible negative results, cost accounting, real Ollama fallback and forced-process recovery tests.

Use personal contribution verbs only for work you performed and can defend. Describe assisted implementation, review and unresolved limitations honestly.

## ML engineering interview

**Why compare fixed strategies?** The best model may dominate, prices can change without quality drift, or prompt features may fail to predict specialization. An oracle knows every answer. A real router knows only prompt and eligible models, prices and prior experience. Measure the gap to a strong simple alternative after paying for feedback.

**How does the bandit learn?** The prompt is context and the selected model is an action. Only a served answer can supply that example's observed reward. Exploration spends traffic to learn about alternatives. Keep full cached matrices inside the evaluator. Log the probability conditional on history and eligibility. A second paired assignment can be deterministic given the first. A fallback chain has a different probability law.

**Walk through an outage.** Keep the intended action immutable. Reserve a ceiling before each attempt. Record failed attempts, including disputed charges. Attribute quality to the responder. An ideal strategy-level evaluation includes the entire chain and a utility for failed service. This release withholds fallback strategy credit rather than inventing that utility. Duplicate requests use a tenant-scoped key. Uncertain exposure remains reserved. Usage settlement does not need a rating.

**What survives a crash?** Commit feedback, budget effects, updated learner state, random state and checkpoints in one SQLite transaction. Compare the durable snapshot and checkpoints after forced exits. The acknowledgment case must advance generation once and reject duplicates. A remote call is outside the transaction. An unknown invoice remains unresolved. The supported boundary is one trusted writer.

**Demonstrate it.** Run the smoke command from [the release notes](RELEASE.md). Point to the original action, second model, usage and delayed update. Open Studio and identify which charts are archived. Never imply these are live customer metrics.

## Applied research discussion

**Derive the reversal.** Out of 1,000 expected challenger outcomes, 350 successes and 65 failures are reported. 350/415 is 84.34%. With 585 unknown outcomes, total success can be 350 to 935. Against a known 50% baseline, the difference can range from −15 to +43.5 percentage points. Those are population identification bounds. A finite experiment also has sampling uncertainty. If the .1 reporting law is actually known, weighting can recover missing mass. Routing propensity alone cannot.

**What does double sampling buy?** Randomly revisit a subset of missing original outcomes and use the known inclusion law. Unanswered revisits retain worst-case endpoints. Pay for requests even if refused. For suspected wrong labels, randomly recheck observed examples too. A second judge with the same systematic mistake provides no independent evidence. Missingness, corrupt labels and a changed user preference require different assumptions.

**Explain the failed external test.** The simulator hid only losses. Every unobserved contribution to win share was zero. The worst-case lower endpoint therefore equaled the actual score. Every genuine winner was already identified. The proposed usefulness test was impossible. This is a design error. A later two-sided sensitivity check is exploratory. The same 73 questions under 500 masks are still 73 questions.

**When should we switch?** Require trusted measurements, a suitable target workload, enough statistical support and a plausible horizon that pays back incremental costs. Keep fixed-look decisions separate from anytime inference. Report credible uncertainty, abstentions, failure modes and opportunity cost. A one-sided quality gain is insufficient if the budget contract fails. A price change typically calls for repricing first.

**How would you reproduce it?** Identify the Git revision, source and dataset hashes, model digests, configuration, seed and metric units. Run strict checks, regrade saved answers, then reproduce paired comparisons in a fresh directory. Compare outputs and retain failed runs. Never describe a previously inspected benchmark as untouched.

## Three explanation levels

**20 seconds.** RouteForge studies when an AI system that picks between language models should change its choice. User ratings are incomplete, and in my simulation a worse model looked far better because most failures went unreported. The project measures that bias, decides when more evidence is worth buying and runs a local service with real models, fallback and crash-safe accounting.

**Two minutes.** A router sees a prompt and picks a model, a contextual bandit problem: you only observe the reward of the model you served. I compared fixed, frozen contextual and adaptive policies on two public benchmarks with the same objective. Three things stood out. First, selective feedback: if every success is reported but only 10% of failures, a 35% model looks like 84%, and randomization does not fix that because selection happens after the outcome. Without assumptions you can only bound the true rate, and here the bound crosses the baseline, so the right answer is to abstain. Second, randomized follow-up audits of missing outcomes can recover the decision, unless the grader itself is wrong in a correlated way. Third, adaptation often did not pay: across 1,020 replay comparisons no paid feedback design beat the best frozen policy, and on an external benchmark the better-scoring adaptive policy cost about 13 times as much. On the engineering side, the FastAPI/SQLite service keeps decision, execution and feedback separate, credits quality to the model that actually answered after a fallback, and commits learner state and budget changes in one transaction, verified by killing the process at each stage.

**Detailed discussion.** Use the applied research section above, the [external study](research/M3_EXTERNAL.md) and the [corruption study](research/M3_STATS.md). Be ready to derive the 84.34% figure, the 35% to 93.5% identification range, why the registered external screen could never pass, and why 500 masks over 73 questions are not 500 independent workloads.

## Concepts to explain in your own words

* **Contextual bandit.** Choose an action from context, observe only that action's reward, and balance exploring alternatives against exploiting the current best.
* **Offline versus online learning.** Offline trains on a fixed log and is then frozen. Online updates while serving, so it pays for exploration in live traffic and can drift.
* **Propensity logging.** Record the probability the policy gave to the chosen action, conditional on history and eligibility, so later off-policy estimates can reweight. It corrects assignment, not missing feedback.
* **Selective-feedback bias.** Outcomes are observed with a probability that depends on the outcome itself. Random assignment happens before that selection and cannot undo it.
* **Double sampling.** Randomly follow up a subset of missing outcomes with a known inclusion law and use them to tighten bounds or estimate the missing mass. Refused follow-ups keep their worst case. Existing statistical method, not a RouteForge invention.
* **Statistical uncertainty.** Separate population identification bounds (what infinite data could not resolve) from sampling intervals (finite data). Fixed-look intervals are invalid under repeated peeking.
* **Abstention.** If the interval contains the decision threshold, recommend no change. It is a valid outcome, not a failure.
* **Routing headroom.** Gap between the best single model and a per-prompt oracle. Large headroom with mostly tied rows and no pre-decision signal is hard to exploit.
* **Adaptation economics.** Learning must repay exploration, labeling and switching costs over a credible horizon. Repricing handles price changes without relearning.
* **Fallback attribution.** The intended action stays immutable. Quality is credited to the responder. Failed attempts are recorded with their charges, and the fallback chain is not credited to the original policy.
* **Transactional recovery.** Feedback, budget, learner state, random state and checkpoint commit together in SQLite, so a crash leaves either the old or new state. Tested by forced process exits.
* **Financial settlement.** Reserve a ceiling per attempt, keep unknown charges unresolved and reconcile billing independently of quality feedback.
* **Experimental reproducibility.** Pin source revision, dataset hashes, configuration, seeds and evaluator. Write new runs to fresh directories and keep failed runs.

## Questions to practice

* *What did you build yourself, and what was assisted?* Answer truthfully. The project was developed with AI coding agents under your direction. Explain the decisions you made and checked, and which parts you can rederive.
* *Is this state of the art?* No. It makes no performance claim. The contribution is an integrated, reproducible audit of when routing changes are justified.
* *Why should I believe the external result?* It is a locked replay with independent recalculation on a public dataset whose headline was known. It is not blinded confirmation, and the retained panel is easier and cheaper than the full benchmark.
* *What failed?* The original monitor favored harm 200/200 times, the registered external usefulness screen was impossible by construction, paid acquisition never beat the frozen control, and the local benchmark was dominated by answer-position bias.
* *Is it production ready?* No. It is a trusted single-writer local service with public demo keys and no invoice authentication.

## Portfolio copy

**GitHub description.** Auditing LLM routing decisions under selective and costly feedback: reproducible bias, abstention and adaptation-economics experiments with a local FastAPI/Ollama routing service.

**CV (English).** RouteForge AI, LLM routing research project (Python, FastAPI, SQLite, scikit-learn, Ollama). Studied when LLM routers should change policy under incomplete feedback. Reproduced a selective-feedback failure (35% model observed at 84%) and implemented an abstaining audit with randomized follow-up. Showed across 1,020 replay comparisons that paid adaptation did not beat a frozen policy. Built a local inference service with fallback attribution, transactional recovery verified by forced process exits, and durable usage settlement.

**CV (français).** RouteForge AI, projet de recherche sur le routage de LLM (Python, FastAPI, SQLite, scikit-learn, Ollama). Étude des conditions dans lesquelles un routeur de LLM doit changer de politique lorsque les retours sont incomplets. Reproduction d'un biais de retour sélectif (un modèle à 35 % observé à 84 %) et mise en œuvre d'un audit avec suivi aléatoire capable de s'abstenir. Sur 1 020 comparaisons rejouées, l'adaptation payante n'a pas dépassé une politique figée. Service d'inférence local avec attribution des replis, reprise transactionnelle vérifiée par arrêts forcés du processus et règlement durable de la consommation.

**Portfolio website.** RouteForge asks a narrow question: when does evidence justify changing which language model answers a request? It shows how incomplete ratings can make a worse model look better, when buying more evidence helps and when it does not, and why a well-chosen frozen policy was often the economically better choice. A local service runs real Qwen models through Ollama with fallback, feedback attribution and crash-safe accounting. All negative results are kept.

**LinkedIn project section.** Research-engineering project on auditing LLM routing decisions under selective and costly feedback. Reproducible experiments on selection bias, evaluator corruption, abstention, workload transfer and adaptation economics, plus a local FastAPI/SQLite routing service with real Ollama inference and forced-crash recovery tests.

**LinkedIn announcement.** I've finished RouteForge AI, a research project on a question that matters for anyone routing traffic between language models: when should a router change its policy? The most useful lesson was a negative one. With selective user feedback, a model with 35% true accuracy looked like 84%, and a randomized comparison picked it every time. I implemented randomized follow-up audits that abstain when the evidence can't settle the question, tested where they break (correlated grading errors), and found that paid adaptation didn't beat a strong frozen policy on the benchmarks I tested. Code, failed experiments and reproduction steps are in the repository. Built with AI coding assistance; the scope, review and conclusions are mine.

Adjust the last sentence so it states your actual role accurately.
