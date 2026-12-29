# Compute: renting a GPU VM and pulling the data

How to rent a fresh Ubuntu GPU VM on Vast.ai or Hyperstack, bootstrap it with
`scripts/vm/bootstrap.sh`, check the download speed, and destroy it.

## Hard rule: destroy every VM

Every VM is **destroyed**, not stopped, when you are done. A stopped VM still
bills storage on Vast.ai ([Vast.ai CLI Hello World](https://docs.vast.ai/cli/hello-world#10-clean-up))
and is still billed on Hyperstack ([Hyperstack pricebook](https://docs.hyperstack.cloud/docs/billing/pricebook)).
At the end of the checklist both provider listings must be empty.

## Vast.ai

1. Install the CLI and set the API key (`~/.config/vastai/vast_api_key`):

   ```bash
   curl -fsSL https://vast.ai/install.sh | bash
   vastai set api-key YOUR_KEY
   ```

   ([Vast.ai CLI Hello World](https://docs.vast.ai/cli/hello-world))

2. Search for a cheap, verified, reliable host with 1 Gbps download and 200 GB
   disk. `inet_down` is in Mb/s, so 1 Gbps is `inet_down>=1000`
   ([search offers reference](https://docs.vast.ai/cli/reference/search-offers)):

   ```bash
   vastai search offers 'verified=true rentable=true reliability>=0.99 inet_down>=1000 disk_space>=200 num_gpus=1' -o dph
   ```

   `-o dph` sorts cheapest first (postfix `-` sorts descending; see the same
   reference). Add `gpu_name=RTX_4090` or similar if you want a specific GPU.

3. Rent the offer ID with 200 GB of disk and direct SSH
   ([create instance reference](https://docs.vast.ai/cli/reference/create-instance),
   [Hello World](https://docs.vast.ai/cli/hello-world)):

   ```bash
   vastai create instance OFFER_ID \
     --image pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime \
     --disk 200 --ssh --direct --label snowblind
   ```

   The image is from the official example. The output has the instance ID in
   `new_contract`. Wait for `status: running` with
   `vastai show instance INSTANCE_ID` (boot is typically 1-5 min per the docs).

4. `vastai ssh-url INSTANCE_ID` prints the host and port. From your operator
   machine, copy the bootstrap script and `.env` and run it:

   ```bash
   scp -P PORT scripts/vm/bootstrap.sh .env root@HOST:~/
   ssh -p PORT root@HOST 'chmod 600 ~/.env && bash ~/bootstrap.sh --env-file ~/.env --dataset cadc --split test'
   ```

5. Destroy it:

   ```bash
   vastai destroy instance INSTANCE_ID
   vastai show instances
   ```

   ([destroy instance reference](https://docs.vast.ai/cli/reference/destroy-instance))

## Hyperstack

Hyperstack has no official CLI; it exposes a REST API and console
([Hyperstack docs index](https://docs.hyperstack.cloud/llms.txt)).

1. In the console, deploy a **1x RTX A6000** VM (about $0.50/hr,
   [Hyperstack RTX A6000 page](https://www.hyperstack.cloud/rtx-a6000)) on an
   Ubuntu image, import or generate an SSH key, and enable SSH access and a
   public IP ([Getting Started](https://docs.hyperstack.cloud/docs/virtual-machines/getting-started)).
   The API-ready VM is typically `ACTIVE` in a few minutes per the same guide.
   Each GPU flavor includes its local NVMe root disk and an ephemeral disk
   mounted at `/ephemeral` ([ephemeral storage](https://docs.hyperstack.cloud/docs/storage/ephemeral),
   [pricebook](https://docs.hyperstack.cloud/docs/billing/pricebook)).

2. Connect as `ubuntu` ([Getting Started](https://docs.hyperstack.cloud/docs/virtual-machines/getting-started)):

   ```bash
   scp -i ~/.ssh/KEY scripts/vm/bootstrap.sh .env ubuntu@VM_IP:~/
   ssh -i ~/.ssh/KEY ubuntu@VM_IP 'chmod 600 ~/.env && bash ~/bootstrap.sh --env-file ~/.env --dataset cadc --split test'
   ```

3. Destroy it via the console, or with the API
   ([delete VM](https://docs.hyperstack.cloud/docs/api-reference/delete-vm)):

   ```bash
   set -a; . ./.env; set +a   # loads HYPERSTACK_API_KEY locally
   curl -X DELETE "https://infrahub-api.nexgencloud.com/v1/core/virtual-machines/$VM_ID" \
     -H "accept: application/json" -H "api_key: $HYPERSTACK_API_KEY"

   # confirm the list is empty
   curl -sS "https://infrahub-api.nexgencloud.com/v1/core/virtual-machines" \
     -H "api_key: $HYPERSTACK_API_KEY"
   ```

   The `api_key` header is the raw key with no prefix, and the base URL is
   `https://infrahub-api.nexgencloud.com/v1` (both from the delete-VM doc).

## Passing `.env` safely

- Copy the file with `scp` and `chmod 600`. Never put keys in the Docker image,
  an `--onstart-cmd`, cloud-init, a public repo, or a shell command line.
- `bootstrap.sh --env-file PATH` copies it into the checkout's `.env` with mode
  `600` and never prints its contents. The repo's `.gitignore` already ignores
  `.env`.
- Remove the uploaded copy when done, and destroy the VM so the disk is gone.

## Bootstrap

`scripts/vm/bootstrap.sh` installs `zstd`, `git`, `curl` and pixi, clones the
repo (`--repo-url`, `--ref`, defaults
`https://github.com/Kyaw-Thiha/snow-blind` and `main`), installs `.env`, runs
`pixi install -e data`, and runs `scripts/data/pull.py` with your flags:

```bash
bash bootstrap.sh --env-file ~/.env --dataset cadc --split test
bash bootstrap.sh --env-file ~/.env --dataset cadc_clear --split train --parts labeled,raw_lidar
bash bootstrap.sh --env-file ~/.env --dataset cadc --drives 2018_03_06/0001 --dest /ephemeral/snowblind
bash bootstrap.sh --dry-run --dataset cadc --split test   # print the plan only
```

`--dest` defaults to `/workspace/snowblind` when `/workspace` is writable (Vast
containers), else `/ephemeral/snowblind` (Hyperstack), else
`~/snowblind-data`. `pull.py` is resumable: re-running skips shards already
unpacked. Run it once per dataset.

## Speed check in the first two minutes

Either compare the generic Cloudflare download rate before pulling, or read the
first `[download] ... (X MB/s)` line from `pull.py`:

```bash
curl -o /dev/null -sS -w '%{speed_download} B/s\n' --max-time 20 \
  'https://speed.cloudflare.com/__down?bytes=200000000'
```

If the first shard downloads below roughly 20 MB/s, or the Cloudflare test is
far below 30 MB/s, destroy the host and rent another one. This threshold is a
heuristic (not measured on a VM): on Kevin's workstation the same Cloudflare
endpoint returned ~67 MB/s and R2 pulls averaged 85-87 MB/s. To drop a slow
host on Vast.ai: `vastai destroy instance INSTANCE_ID`, then search again.

## Expected timings

Measured (2026-12-16, from the R2 dry-run shards on Kevin's workstation; see
`scripts/data/pull.py` logs in the s5 report):

- Per-drive shard sizes: CADC `2018_03_06/0001` labeled 179.8 MB,
  raw_lidar 355.1 MB, raw_poses 0.3 MB; CADC-clear `2018_03_05/0025`
  labeled 190.1 MB, raw_lidar 345.7 MB, raw_poses 0.3 MB.
- Download from R2: 535 MB in 6.3 s (85.2 MB/s) and 536 MB in 6.2 s
  (86.8 MB/s); unpack 120-800 MB/s; total wall 7-10 s per three-shard drive.
- CADC origin server downloads measured earlier: ~29-42 MB/s
  (`docs/data_layout.md`).

Estimates (not measured):

- Per drive ~530 MB, so 75 CADC + 75 CADC-clear drives is roughly 80 GB.
- Full ~80 GB pull takes ~16 min at 85 MB/s, ~45 min at 30 MB/s; one drive
  takes ~10-20 s at those rates.
- Boot time 1-5 min on Vast.ai and "a few minutes" on Hyperstack (provider
  docs, not measured here).
- Actual VM-to-R2 throughput is unverified: no VM has been rented yet. As of
  2026-12-16 only two dry-run drives exist on R2 (`cadc 2018_03_06/0001` and
  `cadc_clear 2018_03_05/0025`, all parts).

## Checklist

- [ ] Offer matches: verified host, reliability >= 0.99, download >= 1 Gbps,
      disk 200 GB; pick the cheapest.
- [ ] `.env` copied with `scp`, never baked into the image or boot script.
- [ ] Bootstrap run with `--env-file`, dataset and split (dry-run first if
      unsure about paths).
- [ ] First shard speed checked within two minutes; drop the host if slow.
- [ ] Results (if any) copied off the VM before teardown.
- [ ] VM **destroyed** (`vastai destroy instance ID` or Hyperstack
      `DELETE /core/virtual-machines/{vm_id}`), not stopped.
- [ ] `vastai show instances` / Hyperstack list-VMs shows nothing left running.
