# Creates local storage and uploads files. Does not start inference.
$ErrorActionPreference = 'Stop'
$rolloutKubeconfig = Join-Path $PSScriptRoot 'dungdongvao.yaml'

function Invoke-RolloutKubectl {
    & kubectl --kubeconfig $rolloutKubeconfig -n default @args
    if ($LASTEXITCODE -ne 0) { throw "kubectl failed: $args" }
}

Push-Location $PSScriptRoot
try {
    foreach ($rolloutFile in @('dungdongvao.yaml', 'src/generate.py', 'src/extract.py', 'data/prompts_50k.jsonl')) {
        if (-not (Test-Path -LiteralPath $rolloutFile)) { throw "Missing required file: $rolloutFile" }
    }
    # Do not overwrite inputs while an existing inference Job is active.
    $rolloutJobs = Invoke-RolloutKubectl get jobs -o json | ConvertFrom-Json
    if ($rolloutJobs.items | Where-Object { $_.metadata.name -like 'qwen-rollout-*' -and $_.status.active -gt 0 }) {
        throw 'An inference Job is active. Wait for it to finish before uploading files.'
    }
    Invoke-RolloutKubectl apply -f storage-setup.yaml
    Invoke-RolloutKubectl wait --for=condition=Ready pod/qwen-rollout-upload --timeout=180s
    Invoke-RolloutKubectl exec qwen-rollout-upload '--' mkdir -p /work/app/src /work/app/data /work/outputs /work/huggingface
    Invoke-RolloutKubectl cp src/generate.py qwen-rollout-upload:/work/app/src/generate.py
    Invoke-RolloutKubectl cp src/extract.py qwen-rollout-upload:/work/app/src/extract.py
    Invoke-RolloutKubectl cp data/prompts_50k.jsonl qwen-rollout-upload:/work/app/data/prompts_50k.jsonl
    Invoke-RolloutKubectl exec qwen-rollout-upload '--' ls -lh /work/app/src/generate.py /work/app/src/extract.py /work/app/data/prompts_50k.jsonl
    # Validate the Job without creating it or allocating a GPU.
    Invoke-RolloutKubectl apply --dry-run=server -f rollout.yaml
    Invoke-RolloutKubectl delete pod qwen-rollout-upload --wait=true --timeout=60s
    Write-Host 'Preparation finished. Inference has NOT been started.'
    Write-Host 'To start: kubectl --kubeconfig ./dungdongvao.yaml apply -f rollout.yaml'
} finally {
    Pop-Location
}
