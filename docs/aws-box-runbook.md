# Runbook: the `interp` GPU box

How to run this repository's notebooks on a GPU in **your own AWS account**, with `scripts/interp`, without leaving an expensive machine running. For anyone working through the notebooks, and for any coding agent working in this repo.

Use the box when a notebook needs a model the laptop can't hold: Qwen3-4B (notebook 06, and scaling up the others) or Qwen3-14B. Every notebook also runs on the laptop with Qwen3-0.6B; start there. You don't need AWS until notebook 04.

---

## Set up your AWS account (once)

Do this a few days before you need the box: step 3 can take a day.

1. **An AWS account, and a user that isn't root.** Sign in to the [AWS console](https://console.aws.amazon.com/), then create an IAM Identity Center user (or an IAM user) for everyday use. If someone else runs the account, ask them for a user with the policy in step 5.
2. **The AWS CLI, signed in.** [Install it](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html), then `aws configure` (access keys) or `aws configure sso` (Identity Center). `aws sts get-caller-identity` should print your account.
3. **GPU quota.** New accounts usually have **0** for GPU instances. The quota is *Running On-Demand G and VT instances* (code `L-DB2E81BA`), counted in vCPUs, per region. Ask for at least what your size needs (8 for small or medium, 16 for large):
   ```bash
   aws service-quotas request-service-quota-increase --region us-east-1 \
     --service-code ec2 --quota-code L-DB2E81BA --desired-value 16
   ```
   Or in the console: Service Quotas → AWS services → Amazon EC2 → search "G and VT". A small first request is approved faster.
4. **A budget alert.** Billing and Cost Management → Budgets → Create budget → *Monthly cost budget*, with an amount you'd be unhappy to exceed (e.g. $50) and your email. It's free, and it's the only thing that tells you about a box you forgot.
5. **Permissions** (only if your user isn't an administrator). The minimum `interp` needs:
   ```json
   {
     "Version": "2012-10-17",
     "Statement": [{
       "Effect": "Allow",
       "Action": [
         "ec2:DescribeInstances", "ec2:DescribeInstanceTypes", "ec2:DescribeInstanceTypeOfferings",
         "ec2:DescribeImages", "ec2:DescribeVpcs", "ec2:DescribeSubnets",
         "ec2:DescribeSecurityGroups", "ec2:CreateSecurityGroup", "ec2:DeleteSecurityGroup",
         "ec2:AuthorizeSecurityGroupIngress", "ec2:RevokeSecurityGroupIngress",
         "ec2:DescribeKeyPairs", "ec2:CreateKeyPair", "ec2:DeleteKeyPair",
         "ec2:RunInstances", "ec2:CreateTags", "ec2:StartInstances", "ec2:StopInstances", "ec2:TerminateInstances",
         "servicequotas:GetServiceQuota", "servicequotas:GetAWSDefaultServiceQuota"
       ],
       "Resource": "*"
     }]
   }
   ```
6. **Install the command and check:** from the `mechinterp` folder, `scripts/interp install` (once: makes `interp` work from any folder), then `interp check` (it only looks). It reports each of the above as `ok` or `FIX`, with the command to fix it.

---

## Pick a size

Set `INTERP_SIZE` before the first `up`; the box keeps its type after that. To change size later: `pull`, `destroy`, then `up` with the new size (this deletes the box's disk and downloaded models).

| `INTERP_SIZE` | Type | GPU | GPU memory | RAM | ≈ $/hour* | Enough for |
|---|---|---|---|---|---|---|
| `small` | g6.2xlarge | L4 | 24 GB | 32 GB | 0.98 | Qwen3-4B in bf16. Not notebook 02 at 4B as written (fp32 plus a second, untrained copy) |
| `medium` | g6e.2xlarge | L40S | 48 GB | 64 GB | 2.24 | Every notebook as written with Qwen3-4B |
| `large` (default) | g7e.4xlarge | RTX PRO 6000 | 96 GB | 128 GB | 4.00 | Qwen3-14B, and everything below |

\*On demand in us-east-1, October 2026; other regions differ. `up` and `start` print the price of the box they start. Memory rule of thumb: parameters × 4 bytes in fp32, × 2 in bf16, plus room for activations; RAM needs about as much again while TransformerLens converts a model.

If no zone has capacity for the first type, `up` tries a fallback with as much GPU memory or more: g5.2xlarge for small, g6e.4xlarge for medium and large.

---

## What the box is

| | |
|---|---|
| Instance | EC2 tagged `Name=interp`, in **us-east-1** |
| Type | set by `INTERP_SIZE` (above); the default is **g7e.4xlarge** |
| Image | AWS Deep Learning AMI (Ubuntu 22.04, Nvidia driver), the newest at creation |
| Disk | 200 GB gp3, kept when stopped, deleted on `destroy` |
| Access | SSH from **this computer's public address only**, re-pinned on every start. Key at `~/.ssh/interp-us-east-1.pem` |
| Repo on the box | `~/mechinterp`, with its own `uv` environment and a Jupyter kernel named `mech-interp` |
| Models on the box | the box's own Hugging Face cache (`~/.cache/huggingface`), on its disk |

It bills **from the moment AWS reports it running** until it's stopped. A stopped box costs only its disk.

Change any of these with environment variables (prefixed, so a stray `NAME` or `TYPE` in your shell can't pick another box): `INTERP_SIZE`, `INTERP_REGION`, `INTERP_TYPE` and `INTERP_FALLBACK_TYPES` (override the size's; empty fallback for none), `INTERP_IDLE_MIN`, `INTERP_MAX_HOURS`, `INTERP_DISK_GB`, `INTERP_NAME`, and for a box another project owns `INTERP_SHARED`, `INTERP_OWNER_BUSY` and `INTERP_OWNER_STAMP`. To keep settings for this computer, put `INTERP_*=value` lines in `.interp.local` at the repository root. It isn't committed, and the environment overrides it.

---

## Using a box another project owns

If you already run a GPU box for another project, `interp` can use it instead of making one of its own. Put the settings in `.interp.local` (not committed):

```bash
INTERP_NAME=<the box's Name tag>
INTERP_REGION=<its region>
INTERP_SHARED=1
INTERP_OWNER_BUSY=<a command, run on the box, that exits 0 while the other project is working>
INTERP_OWNER_STAMP=<a file the other project's idle watchdog reads, if it has one>
```

With `INTERP_SHARED=1`:

- `up` **starts** the box (it never creates one), copies this repo to `~/mechinterp`, sets up its own `uv` environment and kernel there, and adds its watchdog next to the other project's. The other project's files and setup aren't touched.
- The SSH host is still `interp`, and the key is the other project's (`~/.ssh/<name>-<region>.pem`).
- `down` **refuses** while `INTERP_OWNER_BUSY` says the other project is working, and also when it can't reach the box to ask. `interp down --force` stops it anyway. When the box is stopped, it's stopped for both projects.
- `destroy` **refuses**: the disk, key and security group belong to the other project.
- `interp` refuses to run with `INTERP_SHARED=1` and no `INTERP_OWNER_BUSY`.
- The box's disk, RAM and GPU memory are shared too: `interp up` prints the GPU memory in use and the free disk space.

To go back to a box of your own, delete those lines from `.interp.local`.

---

## Commands

Run `scripts/interp install` once, from the `mechinterp` folder. It links the script into `~/.local/bin` (or `INTERP_BIN`) and tells you if that folder needs adding to your PATH. After that, `interp <command>` works from any folder and always acts on this repository. With no command it prints this list.

| Command | Does | Starts a stopped box? | Creates one? |
|---|---|---|---|
| `check` | Is this computer and AWS account ready? Tools, sign-in, default VPC, type sold in the region, GPU quota, image, key, price. **Only looks.** | no | no |
| `state` | Prints `running <address>`, `stopped`, `pending`, `stopping`, or `none`. **Only looks.** | no | no |
| `status` | State, address, uptime, minutes idle, and when the watchdog will stop it | no | no |
| `up` | Starts the box (or creates it), copies the repo up, sets it up (uv, environment, kernel, watchdog), checks the GPU | yes | **yes** |
| `start` | Starts a stopped box and points the `interp` SSH host at it. No copy, no setup | yes | no |
| `ssh` | A shell on the box | yes | no |
| `notebook run` | Opens `/home/ubuntu/mechinterp` in VS Code via Remote-SSH; requires the `code` command in PATH | yes | no |
| `lab` | Runs JupyterLab on the box behind an SSH tunnel and prints its `http://127.0.0.1:8888/lab?token=…` link, for a browser or VS Code's *Existing Jupyter Server*. `INTERP_LAB_PORT` changes the port | yes | no |
| `push` | Copies this repo to the box | yes | no |
| `pull` | Copies the box's repo back here | yes | no |
| `login` | Hugging Face login on the box. Only for gated models (Gemma for notebook 05); Qwen needs none | yes | no |
| `watchdog` | Brings the box's watchdog and its limits up to date | yes | no |
| `down` | Stops the box. **The disk is kept**; GPU billing ends | no | no |
| `destroy` | Terminates the box and deletes its disk, key and security group. Asks you to type `interp` first | no | no |

Note the third column: `ssh`, `notebook run`, `lab`, `push`, `pull`, `login`, `watchdog` and `start` all **start a stopped box**, and it bills from then. To check without starting anything, use `check`, `state` or `status`.

---

## A session, start to finish

```bash
interp check         # first time: is everything ready? (only looks)
INTERP_SIZE=medium interp up   # first time: creates and sets up (several minutes); later: starts it
interp notebook run  # opens VS Code via Remote-SSH; pick the "mech-interp" kernel
# In the notebook: MODEL_NAME = "Qwen/Qwen3-4B" (or 14B), run it
interp pull          # bring notebooks and results home
interp down          # stop it now; don't wait for the watchdog
```

**Once, after the first `up`:** the script prints a line to add at the top of `~/.ssh/config` (`Include ~/.ssh/interp.config`). That file is rewritten on every start, because the box's address changes each time; Remote-SSH and `ssh interp` then always find it.

**After changing code here** (a new notebook, a new dependency): `interp push`, then on the box `uv sync` (or run `interp up` again, which does both and is safe to repeat).

---

## Moving work between laptop and box

Both directions use `rsync --update`: **the newer copy of each file wins**, and nothing is deleted on the other side.

- Work done on the box over Remote-SSH stays there until `pull`. A `destroy` before a `pull` loses it.
- If you edit the same notebook in both places, the later save wins and the other is overwritten. Edit in one place at a time.
- Never copied in either direction: `.venv/`, caches, `.git/`, `.env` and other secrets, `*.pem`. Each side has its own environment, and models download separately on each.

---

## How it stops itself

A watchdog on the box runs every minute and **stops** the instance (stop, not terminate: the disk stays) when either:

- it has been **idle for 60 minutes** (`INTERP_IDLE_MIN`), or
- it has been **up for 12 hours** (`INTERP_MAX_HOURS`), whatever is happening.

"Busy" means any of: the GPU above 5% use (a cell running), an open SSH connection (a shell, or Remote-SSH with a window open), or setup still installing (`uv sync`, a model download, `rsync`).

So an editor window left open keeps the box alive until your laptop sleeps or disconnects, then the 60-minute countdown starts. A long-running cell keeps it busy through the GPU. The 12-hour stop is the backstop for everything else, including a stuck process.

Change the limits: `INTERP_IDLE_MIN=120 interp watchdog`.

**On a shared box** the rules change in two ways:

1. An open SSH connection no longer counts as busy, because the other project may keep one open all the time. A Jupyter kernel that's computing counts instead (more than a second of CPU in the last minute), alongside the GPU, an interactive shell and setup. The other project working (`INTERP_OWNER_BUSY`) also counts.
2. The other project's watchdog may also run, and either one can stop the box. While notebooks work, `interp`'s watchdog touches `INTERP_OWNER_STAMP`, so the other watchdog's countdown resets too. In practice the box stops once both projects have been quiet for the shorter of the two idle times, or 12 hours after it started.

---

## When something goes wrong

| Symptom | Meaning | What to do |
|---|---|---|
| `VcpuLimitExceeded` or "You have requested more vCPU capacity than your current vCPU limit" | Your GPU quota is too low for this size (often 0 in a new account) | Step 3 of *Set up your AWS account*; `interp check` prints the exact request |
| `No capacity for … in any zone` (exit code 75) when **creating** | AWS has no machines of that type free in the region right now | Wait and retry; or another `INTERP_SIZE`, or `INTERP_REGION=…` (quota is per region: run `check` there first) |
| `no default VPC` from `check`, or `create` fails on the subnet | The region's default network was deleted | `aws ec2 create-default-vpc --region us-east-1` |
| `No capacity for this box in its zone right now` when **starting** | A stopped box can only start in the zone its disk lives in | Wait and retry. `destroy` + `up` would place it elsewhere but **deletes the disk and its downloaded models**: only with a reason |
| `Running on <fallback> instead` | The fallback type was used at creation | It has at least the first type's GPU memory; the box keeps that type until destroyed |
| `Key pair interp exists on AWS but … .pem is missing` | The local key was deleted | `destroy`, then `up` (there's no other way to get the key back) |
| SSH times out after your network changed | The security group allows only the address you had at the last start | `interp start` re-pins it to your current address |
| `NO GPU: is the driver too old for this CUDA?` at the end of setup | The AMI's driver doesn't support the locked PyTorch's CUDA | `destroy` + `up` picks up the newest AMI |
| `aws` credential errors when Claude Code runs `interp` | The sandbox can't read `~/.aws/credentials` | Run `interp` commands yourself (`! interp state`) |

---

## Rules that cost money if broken

For agents especially, and for you on a tired evening:

1. **Look before acting.** `check`, `state` and `status` only read. Everything else may start a stopped box, and it bills from then.
2. **Never launch, start, stop, set up or destroy the box without being asked.** `destroy` is for the user only: it deletes the disk and every downloaded model.
3. **Stop it when you're done** (`down`). The watchdog is a backstop, not a plan: an idle hour still bills.
4. **Leave other instances alone.** `interp` only ever acts on the instance, key pair and security group named `interp` (or `INTERP_NAME`). Point `INTERP_NAME` at a box it didn't create only together with `INTERP_SHARED=1` (see *Using a box another project owns*), which stops `interp` from destroying the box or stopping it while its owner is working.
5. **`pull` before `destroy`**, or the box's work is gone.
6. **Have a budget alert** (setup step 4). It's the only safety net that works across every region and every forgotten box.
