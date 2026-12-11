# SSAI: Proposed 10-Week Course Mapping

Updated: December 10, 2026

Status: Planning summary. The existing slide decks, notebooks, and assignments have not been reorganized.

## Course direction

The course should retain a substantive deep-learning identity. Students first learn how the technology works, then use that understanding to assess product design, enterprise adoption, competitive advantage, and industry structure.

- **Weeks 1–5:** technical understanding through lectures, demonstrations, exploratory assignments, and discussion of results.
- **Weeks 6–7:** enterprise decisions, economics, and strategy, supported by cases.
- **Weeks 8–10:** product sprint.

Begin with neural networks and reach embeddings and transformers in Week 3. Once the LLM sequence begins, continue through training, post-training, and agents without returning to a separate vision unit. Remove the standalone classical ML and classical reinforcement-learning lectures.

## Modular mapping

“Current Week” refers to the existing course materials. Move whole teaching blocks at their natural divider or notebook boundaries rather than assembling lectures from individual slides. Each lecture should have two or three major parts.

| New week | Module 1 | Module 2 | Module 3 / application |
| --- | --- | --- | --- |
| **1 — Neural Network Foundations** | Neural-network fundamentals: neurons, loss, gradient descent, hidden layers. **Source: current Week 4, first half.** | Training deeper networks: MNIST, generalization, and the existing NN notebook. **Source: current Week 4, second half.** | Assignment exploration and discussion, integrated into the two modules. |
| **2 — Deep Learning** | CNNs and learned representations. **Source: current Week 5, first half.** | Transfer learning and adaptation. **Source: current Week 5, second half.** | Camera/notebook experiment: compare approaches and investigate generalization failures. |
| **3 — Large Language Models** | Word Embeddings. **Source: current Week 6, Part 1.** | Attention. **Source: current Week 6, Part 2.** | Transformers and LLMs. **Source: current Week 6, Part 3.** Move the tiny-LLM notebook intact to new Week 4. |
| **4 — Training and Adapting LLMs** | Tiny-LLM training experiment. **Source: current Week 6 notebook.** | SFT and RLHF. **Source: current Week 7, first post-training block.** | Synthetic data and distillation. **Source: current Week 7, Synthetic Data block.** |
| **5 — Agents** | Reasoning. **Source: current Week 7, Reasoning block.** | **NEW, short:** agents, tool use, and a brief MCP example. | **NEW activity:** explore an agent completing a task; compare outcomes, failures, and costs. |
| **6 — AI in the Enterprise** | Deployment Approaches: prompting, RAG, fine-tuning. **Source: current Week 8, Part 1.** | **NEW:** enterprise mini-case/workshop requiring a choice under concrete business constraints. | Discussion of implementation, evaluation, and whether to build or buy. |
| **7 — AI Economics and Industry Strategy** | Economics of AI. **Source: current Week 7, complete economics section.** | **NEW:** industry case/discussion. | Apply the existing cost framework to pricing, competitive advantage, and value capture. |
| **8 — Product Sprint: Build** | Development kit and live build. **Source: current Week 8, sprint section.** | Team scoping and architecture choices. | Prototype work. |
| **9 — Product Sprint: Evaluate** | Build and test. **Source: existing build-lab format.** | Instructor/team reviews. | Improve usefulness, reliability, and economics. |
| **10 — Product Sprint: Present** | Product demonstrations. **Source: existing presentation format.** | Technical and business justification. | Discussion and course synthesis. |

## Teaching approach and pacing

The first half should be experiment-led. Use the sequence: **learn the mechanism → predict an outcome → run an experiment → discuss what happened and why**. Assignments should ask students to make controlled comparisons and explain results; formal cases can begin in Weeks 6–7.

Last year's class met for 170 minutes. If that schedule continues, a 15-minute break and 10-minute transition/question buffer leave approximately 145 planned instructional minutes. Allocate time by the demands of each module and activity, not by slide count alone.

- **Week 1:** the existing neural-network lecture is already substantial. Protect time for the guided experiment rather than adding a long introductory survey.
- **Week 2:** CNN mechanics occupies roughly the first half; transfer learning, experimentation, and discussion occupy the second. This is a full deep-learning session using vision as the concrete setting, not a separate full CNN lecture plus another lecture on transfer learning.
- **Week 3:** retain the existing conceptual sequence and give it room. Moving the tiny-LLM notebook to Week 4 avoids crowding the architecture discussion.
- **Week 4:** use prepared training checkpoints where appropriate so the notebook does not consume class time waiting for training. Preserve discussion time for the transition from a base language model to an assistant.
- **Week 5:** reasoning alone is a short existing block. This week requires a substantial guided agent activity and debrief, not merely a few new slides. The activity is a planning placeholder; it has not yet been designed.
- **Weeks 8–10:** protect building, testing, feedback, and presentations from additional lecture content.

## Limited new content

The reorganization should primarily reuse existing technical material. New technical instruction should be limited to a short agents/tool-use module, including a brief MCP example. Avoid expanding this into a separate curriculum on orchestration frameworks or protocol implementation.

New instructional work is concentrated in:

1. A guided agent exploration activity for Week 5.
2. An enterprise decision case/workshop for Week 6.
3. An industry strategy case/discussion for Week 7.
4. Updated sprint prompts connecting technical choices to customer value, reliability, economics, and defensibility.

Potential enterprise questions include choosing a packaged product versus a custom workflow; selecting prompting, RAG, or fine-tuning; evaluating proprietary data advantages; deciding where human review belongs; and measuring whether deployment creates business value.

## Vision demonstration and cases

Retain a visual before/after adaptation demonstration, potentially using a small stationary camera. Compare performance on the same task and then vary examples or conditions to reveal generalization failures. Distinguish a frozen pretrained backbone from actual fine-tuning. Replace the Duckiebot-dependent demonstration to reduce preparation and operational overhead; no replacement hardware has been selected.

The cases actually used last year were **H&M, Carvana, and Amazon**. The Waymo case was **not used**. Reuse is optional: preserve the successful short mini-case format, but select or create cases based on the revised learning objectives. Specific cases for Weeks 6–7 remain undecided.

## Existing source materials

- [Current Week 4: Neural Networks](Slides/Week%204/Week4.pptx)
- [Current Week 5: Computer Vision and CNNs](Slides/Week%205/Week5.pptx)
- [Current Week 6: Transformers and LLMs](Slides/Week%206/Week6.pptx)
- [Current Week 7: LLM Training and Economics](Slides/Week%207/Week7.pptx)
- [Current Week 8: Deployment Approaches and Product Sprint](Slides/Week%208/Week8.pptx)
- [Neural-network notebook](Notebooks/Week4.ipynb)
- [CNN filters notebook](Notebooks/Week5A.ipynb)
- [Transfer-learning notebook](Notebooks/Week5B.ipynb)
- [Tiny-LLM notebook](Notebooks/Week6.ipynb)
- [Syllabus](Syllabus/Syllabus.docx)
- [Existing mini-cases](Cases/Active%20Cases/)
