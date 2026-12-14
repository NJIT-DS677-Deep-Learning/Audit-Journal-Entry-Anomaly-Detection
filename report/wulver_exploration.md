# Wulver exploration (Milestone 2, deliverable 4)

The Canvas page "Wulver HPC Cluster Guidelines" is the official guide; if any step below differs from it, follow Canvas. Public NJIT HPC docs: https://hpc.njit.edu

## Steps

Follow the Canvas page "Wulver HPC Cluster Guidelines" for the environment build (its Steps 4 to 6 and Appendix B). This table adds the project specific checks.

| # | Do this | Command or place | Write down |
|---|---|---|---|
| 1 | Connect the NJIT VPN, then log in | MobaXterm: `ssh YOUR_UCID@wulver.njit.edu` | Login node (login01 or login02) |
| 2 | Find your real course account and directory | `sacctmgr show assoc user=$USER format=account%60` and `ls -d /course/2026/*/ds/677/*/$USER` | The account string and folder path |
| 3 | Go to your course directory | `cd <the folder from step 2>` | |
| 4 | See the partitions | `sinfo -s` | That `course` and `course_gpu` exist |
| 5 | Build the ds677 env (Canvas guide, Step 6) | `sbatch install_ds677.sh`, hook, `sbatch verify_ds677.sh` | Build time, "All checks passed", GPU name |
| 6 | Upload the project | MobaXterm left panel: drag the project folder into the course directory; the CSV goes into `data/raw/` | |
| 7 | Edit the test job | In `experiments/wulver/hello_test.sbatch`, set `--account` and `ENV_PATH` | |
| 8 | Submit the test job | `sbatch experiments/wulver/hello_test.sbatch` | The job id |
| 9 | Watch it | `squeue -u $USER` | State (PD pending, R running) |
| 10 | Read the output and usage | `cat experiments/wulver/logs/hello_test.<jobid>.out` and `sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS` | Node, versions, baseline line, run time, memory |

Expected baseline line in the output (same as on the laptop):
`rules_amount  P@100=0.470  P@1000=0.245 ...`

## Report (submitted for Milestone 2)

> **Wulver exploration report**
>
> **Access:** On November 8, 2026 I connected to the NJIT VPN and logged in with SSH from MobaXterm (`ssh mr2262@wulver.njit.edu`), landing on login node login02. My course directory is `/course/2026/fall/ds/677/ikoutis/mr2262`. The example path in the guide (`/course/2026/summer/...`) gave "Permission denied", so I located the fall directory instead. `sacctmgr show assoc user=$USER` listed my DS 677 account, `2026-fall-ds-677-ikoutis-mr2262`, next to an account from another course, which I made sure not to use.
>
> **Environment build:** Following the guide, I loaded Miniforge3 and confirmed that a named environment would land in my small home quota (`conda config --show envs_dirs`), so I built the `ds677` environment by prefix inside my course directory. I created `ds677.yml`, `install_ds677.sh` and `verify_ds677.sh`, and ran the build as a CPU batch job (job 1546494, `course` partition, `course` QoS, 4 tasks, 16 GB) rather than on the login node. It finished in about 10 to 15 minutes. I then installed the libstdc++ activation hook.
>
> **GPU verification:** I submitted `verify_ds677.sh` to the `course_gpu` partition with one A100 10 GB MIG slice (job 1546512). After a short wait in the queue it reported Python 3.11.18, PyTorch 2.15.0 (CUDA 13.2 build), pandas 3.0.6 and scikit-learn 1.9.1, `cuda.is_available() : True` on an NVIDIA A100 PCIe 40GB MIG 2g.10gb slice, a 4096 by 4096 matrix multiply in about 1.0 s, and "All checks passed".
>
> **What I learned and issues:** The course directory path depends on the term, so the account and folder must come from my own access details, not the example. MobaXterm's file panel stalled on uploads (likely the two factor login on its separate connection), so I created the files by pasting them into the terminal; for larger project files I will use the OnDemand file manager. Jobs keep running after I disconnect, and `squeue -u $USER` and `tail -F` let me check on them.
>
> **Plan for Milestone 3:** My project's 5 seed autoencoder runs and the perturbation study (train on fiscal year 2023, score fiscal year 2024) will run as SLURM job arrays from my course directory using this environment, one configuration per array task. Each autoencoder run takes about 2 minutes of CPU time on the full ledger, so the course allocation is more than enough.
