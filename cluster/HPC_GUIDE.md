# HPC Cluster Quick Guide

## Connect to the cluster

SSH into the cluster:

```bash
ssh dsbwl26_team013@conduit.hpc.uni-saarland.de
```

After that the password must be entered.

---

## Uploading Code (from Windows)

Run the batch script from the repo root — it syncs all `.py`, `.sh`, and `.sub` files:

```bat
.\cluster\update_cluster.bat
```

Always run this after any code change before submitting a new job.

---

## Submitting a Job

After connecting to the cluster:

```bash
condor_submit ~/data-science/cluster/train_lstm_ae.sub
```

---

## Monitoring

```bash
condor_q                       # see your running/pending jobs
condor_q -hold                 # see jobs on hold + reason
condor_q -hold <jobid>         # details for a specific job
condor_rm <jobid>              # cancel a job
```

---

## Reading Logs

Logs land in `~/data-science/cluster/logs/` after the job runs:

```bash
# Replace <ClusterId> and <ProcId> with the numbers from condor_q
tail -f ~/data-science/cluster/logs/train.<ClusterId>.<ProcId>.out   # live stdout
cat    ~/data-science/cluster/logs/train.<ClusterId>.<ProcId>.err    # errors
```

---

## Typical Workflow

1. Edit code locally
2. Run `cluster\update_cluster.bat`
3. SSH in → `condor_submit ~/data-science/cluster/train_lstm_ae.sub`
4. Monitor with `condor_q`, check logs when done
5. Download results:

   ```bash
   scp dsbwl26_team013@conduit.hpc.uni-saarland.de:~/data-science/results/output/* .
   ```
