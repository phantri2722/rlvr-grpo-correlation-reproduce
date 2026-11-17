# Kubernetes inference

The Job uses `vllm/vllm-openai:v0.8.5` directly. No custom Dockerfile or image
registry account is needed. The code and prompts are uploaded to the cluster's
local PVC rather than included in an image.

Prepare or refresh the inputs from PowerShell in this directory:

```powershell
./prepare-k8s.ps1
```

This creates the `qwen-rollout-storage` PVC and a temporary upload pod, copies
the two Python files and prompts, validates the Job, and removes the upload pod.
It does not run inference. If preparation fails, correct the reported error and
rerun it. The existing PVC and generated outputs are preserved.

Start inference yourself:

```powershell
kubectl --kubeconfig ./dungdongvao.yaml apply -f rollout.yaml
kubectl --kubeconfig ./dungdongvao.yaml -n default get pods -w
kubectl --kubeconfig ./dungdongvao.yaml -n default logs -f job/qwen-rollout-full
```

The Job is named `qwen-rollout-full`, in namespace `default`. It requests one
H200 and generates eight completions per prompt using Qwen2.5-1.5B-Instruct.
The public image must be reachable from the cluster; first startup also downloads
the model from Hugging Face. These downloads can take several minutes.

Paths on the PVC:

- Code: `/work/app/src/`
- Prompts: `/work/app/data/prompts_50k.jsonl`
- Model cache: `/work/huggingface/`
- Responses: `/work/outputs/full/`

The `local-path` volume survives pod restarts but depends on the node's disk.
Do not delete its PVC. A 50Gi request may not enforce a disk quota.

To download outputs after the Job has stopped, temporarily recreate the upload
pod and mount the same PVC:

```powershell
kubectl --kubeconfig ./dungdongvao.yaml apply -f storage-setup.yaml
kubectl --kubeconfig ./dungdongvao.yaml -n default wait --for=condition=Ready pod/qwen-rollout-upload --timeout=180s
kubectl --kubeconfig ./dungdongvao.yaml -n default cp qwen-rollout-upload:/work/outputs/full ./outputs/full
kubectl --kubeconfig ./dungdongvao.yaml -n default delete pod qwen-rollout-upload
```

Completed Jobs do not rerun with `apply`. To resume a failed run, delete only
the Job and apply it again, preserving the PVC. The script skips completed
shards. Keep the same inputs, arguments, and output directory when resuming.
For a different experiment, use a different output directory.
