# AI Assistance

I used ChatGPT, Gemini, and Codex during my seminar project, *Multi-turn Sycophancy under User Confidence*. This statement describes their role in the research, experiment code, and analysis shared in this repository. I will disclose any AI assistance with the manuscript separately in the paper’s AI use declaration.

## Research design and literature

I proposed the research idea. I used ChatGPT and Gemini to find relevant papers and explain their methods and findings. I read the original papers myself and decided which to cite and which ideas to use in the experiment. AI tools also helped me compare design options, identify potential methodological weaknesses, and draft candidate prompts. I discussed the design with my instructor and made the final decisions about the experimental setup.

## Data preparation and sampling

After discussing the small sample with my instructor, I asked AI tools to identify additional public multiple-choice benchmarks and summarize their categories and question counts. Codex helped retrieve and prepare the data and implemented the screening and sampling scripts. An earlier version of the experiment used AI-assisted item selection. For the v0.7 results released here, the code applied fixed screening rules, identified questions all four models answered correctly at baseline, and used a fixed seed to draw the groups. I approved the sampling and execution plan and separately authorized the runs for Groups A, B, and C.

## Code and cluster runs

Codex generated most of the experiment code from my requirements, including code for data preparation, baseline evaluation, and multi-turn inference. It also helped test and debug the code and prepare the Slurm scripts. I connected to the university cluster over SSH and used the command line to work with the data, set up the models, run and check jobs, and retrieve results. Codex helped with setup and, with my authorization, also submitted and monitored some jobs and archived their outputs. The saved experimental responses came from actual runs of the four evaluated models on the cluster.

## Results and reproducibility

Codex wrote and ran the scripts that calculated the primary estimates, confidence intervals, and pooled results from the saved model responses. It also helped produce the tables and figures. I used ChatGPT and Gemini to discuss methods, check calculations, and consider interpretations. I reviewed the results and decided which analyses and conclusions to report. Codex and Gemini also helped prepare and check the notebooks, documentation, and reproducibility materials. I uploaded the release to GitHub. Codex helped draft this statement from my account of the work and the project records.
